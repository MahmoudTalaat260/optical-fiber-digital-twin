"""
simulator.py
============
End-to-end time-domain physical-layer simulator.

Signal chain (all in one complex FFT of the whole PRBS frame):

    PRBS-11 bits  ->  NRZ-OOK drive  ->  source (LED P/I or VCSEL L-I with clipping)
    ->  multimode fibre (exact total loss + Gaussian modal/chromatic transfer function)
    ->  PIN photodiode (responsivity, dark current, 2 ns pole)
    ->  TIA + 4th-order Bessel-Thomson filter  ->  sample-by-sample independent noise
    ->  CDR sampling-phase optimisation  ->  eye metrics  ->  three BER estimates

The three BER estimates are:

1. ``ber_theory``   - closed form Gaussian OOK with the live noise variances.
2. ``ber_mc``       - vectorised Monte-Carlo bit-error counting (1e5 .. 1e6 bits, 95 % CI).
3. ``ber_semi``     - exact pattern-dependent semi-analytical BER: every PRBS bit keeps its
                      own dispersed, ISI-distorted noiseless sample y_k and its own noise
                      sigma_k, and the conditional Gaussian tails are averaged:
                          BER = (1/N) sum_k 0.5 erfc(|y_k - I_th| / (sqrt(2) sigma_k))
                      which reaches 1e-15 without simulating 1e15 bits.

Everything is driven by :class:`coupled_physics.PhysicsResult`, so a bend, a hot junction,
an aged source or a cut changes the waveform that comes out of this module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sg
from scipy.special import erfc

import config as cfg
import coupled_physics as cp
from config import Q_E, dbm


# --------------------------------------------------------------------------------------
# PRBS generators (real LFSR, not a lookup table)
# --------------------------------------------------------------------------------------
def prbs(order: int, n_bits: int, seed: int = 0x7FF) -> np.ndarray:
    """Maximal-length PRBS from a Fibonacci LFSR.

    Taps: x^7 + x^6 + 1 for order 7, x^11 + x^9 + 1 for order 11 (IEEE 802.3).
    Returns ``n_bits`` bits as an int8 array starting after the seed.
    """
    taps = {7: (7, 6), 11: (11, 9), 15: (15, 14), 31: (31, 28)}
    if order not in taps:
        raise ValueError(f"unsupported PRBS order {order}")
    t1, t2 = taps[order]
    state = seed & ((1 << order) - 1)
    if state == 0:
        state = 1
    out = np.empty(n_bits, dtype=np.int8)
    for i in range(n_bits):
        bit = ((state >> (t1 - 1)) ^ (state >> (t2 - 1))) & 1
        out[i] = state & 1
        state = ((state << 1) | bit) & ((1 << order) - 1)
    return out


def prbs11(n_bits: int = 2047, seed: int = 0x7FF) -> np.ndarray:
    """PRBS-11, 2047 bits per period."""
    return prbs(11, n_bits, seed)


def prbs7(n_bits: int = 127, seed: int = 0x7F) -> np.ndarray:
    """PRBS-7, 127 bits per period (the reference report's pattern)."""
    return prbs(7, n_bits, seed)


# --------------------------------------------------------------------------------------
# Frequency-domain building blocks
# --------------------------------------------------------------------------------------
def _first_order(f_hz: np.ndarray, t_rise_s: float) -> np.ndarray:
    """First-order low-pass with the given 10-90 % rise time."""
    tau = max(t_rise_s, 1e-15) / 2.197
    return 1.0 / (1.0 + 2j * np.pi * f_hz * tau)


def _gaussian_lp(f_hz: np.ndarray, sigma_s: float) -> np.ndarray:
    """Gaussian low-pass with RMS width sigma (dispersion impulse response)."""
    return np.exp(-0.5 * (2.0 * np.pi * f_hz * sigma_s) ** 2)


def _hermitian(H_pos: np.ndarray, ff: np.ndarray) -> np.ndarray:
    """Build a Hermitian response on the full FFT grid from the positive-frequency part."""
    return np.where(ff >= 0, H_pos, np.conj(H_pos))


def filt(x: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Filter a real signal by H on the FFT grid (zero-phase, frame-periodic)."""
    return np.real(np.fft.ifft(np.fft.fft(x) * H))


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------
@dataclass
class SimResult:
    # configuration
    design_key: str
    nbits: int
    sps: int
    Rb_Hz: float
    dt_s: float
    bits: np.ndarray

    # waveforms (one PRBS period)
    t_s: np.ndarray
    x_nrz: np.ndarray
    i_drive_A: np.ndarray
    p_tx_W: np.ndarray
    p_rx_W: np.ndarray
    i_pd_A: np.ndarray
    v_out_V: np.ndarray
    v_noisy_V: np.ndarray
    decisions: np.ndarray

    # decision
    phase_samples: int
    threshold_A: float
    threshold_opt_A: float
    threshold_mid_A: float
    errors: int

    # eye metrics
    eye: dict
    # BER estimates
    ber_theory: float
    ber_semi: float
    ber_mc: float
    mc_bits: int
    mc_ci95: float
    sensitivity_semi_dBm: float
    sensitivity_theory_dBm: float

    # bandwidth bench
    t_rise_s: float
    B_sys_Hz: float

    # equaliser
    ffe: dict

    # physics snapshot used
    phys: cp.PhysicsResult | None = None
    meta: dict = field(default_factory=dict)

    def status(self) -> str:
        return self.phys.link_status if self.phys is not None else "n/a"


# --------------------------------------------------------------------------------------
# Chain construction
# --------------------------------------------------------------------------------------
def _chain(state: cfg.SystemState, phys: cp.PhysicsResult, n: int, dt: float):
    """Return the FFT grid and every transfer function of the link."""
    ff = np.fft.fftfreq(n, dt)
    fabs = np.abs(ff)

    # ---- transmitter ----
    src = cfg.get_design(state.design).source
    if state.design == "A":
        # LED: linear P/I, driver edge limited by the datasheet 3 ns
        H_tx = _first_order(fabs, phys.t_r_TX_s)
        H_tx = _hermitian(H_tx, ff)
        i_drive = None
    else:
        # VCSEL: driver edge (current) then the source's own 90/120 ps pole
        t_drv = math.sqrt(max(phys.t_r_TX_s ** 2 - src.t_rise_s ** 2, (0.05e-9) ** 2))
        H_tx = _first_order(fabs, t_drv) * _first_order(fabs, src.t_rise_s)
        H_tx = _hermitian(H_tx, ff)
        i_drive = None

    # ---- fibre: modal + chromatic dispersion as one Gaussian ----
    d = cfg.get_design(state.design)
    BW_modal_km = (d.fiber.OFL_MHz_km if d.key == "A" else d.fiber.EMB_MHz_km) * 1e6
    t_modal = phys.t_modal_s
    t_chrom = phys.t_chrom_s
    # split the rms widths: modal is Gaussian with 10-90 t_modal, chromatic uses FWHM/2.355
    sig_mod = t_modal / 2.197 if t_modal > 0 else 1e-18
    sig_chrom = t_chrom / 2.355 if t_chrom > 0 else 1e-18
    H_fib = _hermitian(_gaussian_lp(fabs, math.hypot(sig_mod, sig_chrom)), ff)

    # ---- receiver: PIN pole + TIA loop + 4th-order Bessel ----
    rx = d.receiver
    C_T = phys.C_T_F
    Rf = phys.Rf_ohm
    Cf = rx.Cf_pF * 1e-12
    C_T_ref = (rx.Cj_pF_at_5V + rx.Cin_pF + rx.Cstray_pF) * 1e-12
    GBW = 2.0 * math.pi * Rf * C_T_ref * (float(state.B_TIA_MHz) * 1e6) ** 2
    H_rx_pos, _ = cp.rx_transfer_function(fabs, Rf, Cf, C_T, GBW, rx.A0_dB,
                                          rx.bessel_fc_Hz, rx.bessel_order)
    H_rx = _hermitian(H_rx_pos, ff)
    H_pd = _hermitian(_first_order(fabs, rx.t_pd_s), ff)
    H_enc = _hermitian(1.0 + 2j * np.pi * fabs * Rf * (C_T + Cf), ff)

    return dict(ff=ff, fabs=fabs, H_tx=H_tx, H_fib=H_fib, H_rx=H_rx, H_pd=H_pd,
                H_enc=H_enc, Rf=Rf, C_T=C_T)


# --------------------------------------------------------------------------------------
# Noise generation
# --------------------------------------------------------------------------------------
def _noise_waveform(n: int, dt: float, chain: dict, phys: cp.PhysicsResult,
                    state: cfg.SystemState, sigma_per_sample: np.ndarray,
                    rng: np.random.Generator) -> np.ndarray:
    """Band-limited receiver noise, Parseval-calibrated to the analytic sigma per sample.

    The spectral shape is the physical one (white thermal/shot/dark/ambient/EMI filtered by
    the receiver, plus the frequency-weighted en-C term); the amplitude is then normalised
    so that the time-domain RMS equals the analytic sqrt(sigma^2) of the sample. The
    verification suite checks that normalisation to within 2 %.
    """
    rx = cfg.get_design(state.design).receiver
    Rf = chain["Rf"]
    T = phys.T_amb_K
    # white part (A^2/Hz) at the mean signal level
    i_mean = 0.5 * (phys.I_mark_A + phys.I_space_A)
    S_white = (4.0 * cfg.K_B * T / Rf
               + 2.0 * Q_E * (max(i_mean, 0.0) + phys.I_dark_A)
               + 2.0 * Q_E * phys.R_A_per_W * max(state.ambient_light_uW, 0.0) * 1e-6)
    S_white += (max(state.emi_index, 0.0) * cfg.coupling("emi_noise_full_scale")) ** 2 / phys.B_n_Hz
    S_enc = (rx.en_V_per_rtHz / Rf) ** 2 * np.abs(chain["H_enc"]) ** 2

    fs = 1.0 / dt
    w1 = rng.standard_normal(n)
    w2 = rng.standard_normal(n)
    amp1 = np.sqrt(np.maximum(S_white, 0.0) * fs / 2.0)
    amp2 = np.sqrt(np.maximum(S_enc, 0.0) * fs / 2.0)
    X = (amp1 * w1 + amp2 * w2) * chain["H_rx"]
    x = np.real(np.fft.ifft(X))
    rms = np.std(x)
    if rms <= 0:
        return np.zeros(n)
    x = x / rms
    return x * sigma_per_sample


def sigma_per_sample(phys: cp.PhysicsResult, i_signal: np.ndarray) -> np.ndarray:
    """Analytic sigma for each sample, including signal-dependent shot noise and RIN."""
    i = np.clip(i_signal, 0.0, None)
    RIN = 10.0 ** (cfg.get_design(phys.design_key).source.RIN_dB_per_Hz / 10.0)
    var = (phys.noise.variances["thermal"] + phys.noise.variances["tia"]
           + phys.noise.variances["dark"] + phys.noise.variances["ambient"]
           + phys.noise.variances["emi"]
           + 2.0 * Q_E * i * phys.B_n_Hz
           + i * i * RIN * phys.B_n_Hz)
    return np.sqrt(np.maximum(var, 0.0))


# --------------------------------------------------------------------------------------
# CDR and eye metrics
# --------------------------------------------------------------------------------------
def sample_at(wave: np.ndarray, nbits: int, sps: int, phase: int) -> np.ndarray:
    """Sample the periodic waveform once per bit at the given phase offset."""
    idx = (np.arange(nbits) * sps + phase) % wave.size
    return wave[idx]


def best_phase(wave: np.ndarray, bits: np.ndarray, sps: int) -> tuple[int, np.ndarray]:
    """CDR: pick the sampling phase with the largest eye opening (centre of the best run)."""
    nbits = bits.size
    openings = np.empty(sps)
    for p in range(sps):
        v = sample_at(wave, nbits, sps, p)
        v1 = v[bits == 1]
        v0 = v[bits == 0]
        openings[p] = (v1.min() if v1.size else 0.0) - (v0.max() if v0.size else 0.0)
    best = openings.max()
    if not np.isfinite(best):
        return 0, openings
    good = np.where(openings >= best - 0.10 * (best - openings.min()))[0]
    # longest circular run of good phases, then its centre
    runs = np.split(good, np.where(np.diff(good) != 1)[0] + 1)
    if good.size and (good[0] == 0 and good[-1] == sps - 1):
        runs[0] = np.concatenate([runs[-1], runs[0]])
        runs = runs[:-1]
    run = max(runs, key=len)
    return int(round(float(run.mean()))) % sps, openings


def eye_metrics(wave: np.ndarray, bits: np.ndarray, sps: int, dt: float,
                threshold: float, ER_linear: float,
                clean: np.ndarray | None = None) -> dict:
    """Eye height, width, Q, deterministic and random jitter, penalties.

    ``wave`` is the noisy TIA output in volts; ``clean`` (optional) is the noiseless one and
    is used for the eye width, so the width is not set by the noise extremes.
    """
    nbits = bits.size
    phase, openings = best_phase(wave, bits, sps)
    v = sample_at(wave, nbits, sps, phase)
    v1 = v[bits == 1]
    v0 = v[bits == 0]
    mu1, mu0 = float(v1.mean()), float(v0.mean())
    s1, s0 = float(v1.std()), float(v0.std())
    height = float(v1.min() - v0.max())
    amp = mu1 - mu0

    # eye width on the noiseless waveform: phases whose opening exceeds half the maximum
    ref = clean if clean is not None else wave
    ref_phase, ref_open = best_phase(ref, bits, sps)
    width_ui = float(np.sum(ref_open >= 0.5 * ref_open.max())) / sps

    # jitter: every level crossing, measured against the ideal boundary one half bit away
    # from the CDR sampling instant
    level = 0.5 * (mu1 + mu0)
    w = wave                      # jitter is measured on the noisy waveform
    d = w - level
    idx = np.where(d[:-1] * d[1:] < 0)[0]
    dev = []
    for i in idx:
        frac = d[i] / (d[i] - d[i + 1]) if d[i] != d[i + 1] else 0.0
        t_samp = i + frac
        rel = (t_samp - phase - sps / 2.0) % sps
        dev.append(rel / sps - 0.5)
    if len(dev) > 4:
        dev = np.asarray(dev)
        rj = float(dev.std())
        dj = float(np.percentile(dev, 99) - np.percentile(dev, 1))
    else:
        rj, dj = float("nan"), float("nan")

    q = (mu1 - mu0) / (s1 + s0) if (s1 + s0) > 0 else float("inf")
    r = 1.0 / max(ER_linear, 1.0)
    er_penalty = 10.0 * math.log10((1.0 + r) / (1.0 - r)) if r < 1 else float("inf")
    eop = 10.0 * math.log10(amp / height) if height > 0 else float("inf")

    return dict(phase=phase, phase_ns=phase * dt * 1e9, height=height, height_mV=height * 1e3,
                width_ui=width_ui, mu1=mu1, mu0=mu0, sigma1=s1, sigma0=s0, q=q,
                rj_ui=rj, dj_ui=dj, er_penalty_dB=er_penalty, eop_dB=eop,
                opening_max=float(ref_open.max()), openings=ref_open, samples=v,
                v1=v1, v0=v0, level=level)


# --------------------------------------------------------------------------------------
# BER methods
# --------------------------------------------------------------------------------------
def ber_semi_analytic(y: np.ndarray, sigma: np.ndarray, threshold: float) -> float:
    """Pattern-dependent semi-analytical BER (ISI aware, no Monte-Carlo needed).

    y_k is the noiseless dispersed sample of bit k, sigma_k its own noise, so every ISI
    pattern contributes its exact conditional tail probability.
    """
    if y.size == 0:
        return 0.5
    z = np.abs(y - threshold) / (math.sqrt(2.0) * np.maximum(sigma, 1e-18))
    return float(np.mean(0.5 * erfc(z)))


def optimal_threshold_samples(y: np.ndarray, bits: np.ndarray, sigma: np.ndarray,
                              n_grid: int = 401) -> float:
    """Threshold that minimises the semi-analytical BER over the sampled eye."""
    y1, y0 = y[bits == 1], y[bits == 0]
    if y1.size == 0 or y0.size == 0:
        return float(np.mean(y))
    lo = float(np.percentile(y0, 99.5))
    hi = float(np.percentile(y1, 0.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(y.min()), float(y.max())
        if hi <= lo:
            return float(y.mean())
    grid = np.linspace(lo, hi, n_grid)
    bers = [ber_semi_analytic(y, sigma, th) for th in grid]
    return float(grid[int(np.argmin(bers))])


def monte_carlo_ber(y: np.ndarray, bits: np.ndarray, sigma: np.ndarray, threshold: float,
                    n_bits: int = 200_000, rng: np.random.Generator | None = None) -> tuple[float, int, float]:
    """Vectorised Monte-Carlo error count on the sampled eye. Returns (BER, errors, CI95)."""
    if rng is None:
        rng = np.random.default_rng(12345)
    reps = int(math.ceil(n_bits / max(y.size, 1)))
    ys = np.tile(y, reps)
    bs = np.tile(bits, reps)
    ss = np.tile(sigma, reps)
    r = ys + ss * rng.standard_normal(ys.size)
    err = int(np.sum((r > threshold).astype(np.int8) != bs))
    n = ys.size
    p = err / n
    ci = 1.96 * math.sqrt(max(p * (1.0 - p), 1e-12) / n)
    return p, err, ci


def sensitivity_from_curve(p_grid_dbm: np.ndarray, ber: np.ndarray, target: float = 1e-9) -> float:
    """Interpolate (log10 BER) versus received power to find the target BER point."""
    lb = np.log10(np.clip(ber, 1e-300, 1.0))
    ok = np.isfinite(lb)
    p, lb = p_grid_dbm[ok], lb[ok]
    if p.size < 2:
        return float("nan")
    tgt = math.log10(target)
    if lb.min() > tgt:
        return float("nan")
    idx = int(np.argmax(lb < tgt))
    if idx == 0:
        return float(p[0])
    x0, x1 = p[idx - 1], p[idx]
    y0, y1 = lb[idx - 1], lb[idx]
    if y1 == y0:
        return float(x0)
    return float(x0 + (x1 - x0) * (tgt - y0) / (y1 - y0))


# --------------------------------------------------------------------------------------
# Task 9 equaliser
# --------------------------------------------------------------------------------------
def ffe_mmse(y: np.ndarray, bits: np.ndarray, n_taps: int = 3, regularisation: float = 1e-9) -> dict:
    """T-spaced MMSE feed-forward equaliser trained on the known PRBS sequence.

    Returns the taps, the equalised samples, and the ISI/eye improvement. The taps are
    solved from the normal equations of the tapped-delay-line model; the equaliser is then
    applied to the same samples, so the reported gain is the real ISI recovery, not a
    relabelled number.
    """
    if n_taps not in (3, 5):
        raise ValueError("n_taps must be 3 or 5")
    n = y.size
    half = n_taps // 2
    # the receiver is AC coupled, so the equaliser works on the zero-mean eye. Without this
    # the least-squares fit spends its taps nulling the DC offset and the solution explodes.
    level = 0.5 * (float(y[bits == 1].mean()) + float(y[bits == 0].mean()))
    y_ac = y - level
    yc = np.concatenate([y_ac[-half:], y_ac, y_ac[:half]]) if half else y_ac
    A = np.empty((n, n_taps))
    for k in range(n_taps):
        A[:, k] = yc[k:k + n]
    d = (2.0 * bits.astype(float) - 1.0)          # target: -1 / +1, zero mean
    ATA = A.T @ A + regularisation * np.eye(n_taps) * np.trace(A.T @ A) / n_taps
    ATd = A.T @ d
    taps = np.linalg.solve(ATA, ATd)
    z = A @ taps
    z1, z0 = z[bits == 1], z[bits == 0]
    th = 0.0                                     # the AC-coupled eye is centred on zero
    ber = float(np.mean(0.5 * erfc(np.abs(z - th) / (math.sqrt(2.0) * max(z.std(), 1e-12)))))
    amp_before = max(float(y[bits == 1].mean() - y[bits == 0].mean()), 1e-12)
    amp_after = max(float(z1.mean() - z0.mean()), 1e-12)
    return dict(taps=taps, y_eq=z, threshold=th, level=level, ber_gaussian=ber,
                eye_before=float(y[bits == 1].min() - y[bits == 0].max()),
                eye_after=float(z1.min() - z0.max()),
                eye_before_norm=float((y[bits == 1].min() - y[bits == 0].max()) / amp_before),
                eye_after_norm=float((z1.min() - z0.max()) / amp_after),
                amp_before=amp_before, amp_after=amp_after,
                boost_dB=float(20.0 * math.log10(max((z1.min() - z0.max()) / amp_after, 1e-12)
                                                 / max((y[bits == 1].min() - y[bits == 0].max())
                                                       / amp_before, 1e-12))))


# --------------------------------------------------------------------------------------
# Step and frequency response bench
# --------------------------------------------------------------------------------------
def step_response(state: cfg.SystemState, phys: cp.PhysicsResult, n: int = 8192):
    """End-to-end step response and frequency response of the live chain."""
    dt = 1.0 / (phys.Rb_Hz * state.sps)
    chain = _chain(state, phys, n, dt)
    ff = chain["ff"]
    H = chain["H_tx"] * chain["H_fib"] * chain["H_pd"] * chain["H_rx"]
    x = np.zeros(n)
    x[n // 4: 3 * n // 4] = 1.0
    st = np.real(np.fft.ifft(np.fft.fft(x) * H))
    seg = st[n // 4 - 200: n // 4 + 1200]
    seg = (seg - seg[0]) / (seg[-1] - seg[0]) if seg[-1] != seg[0] else seg
    i10 = int(np.argmax(seg >= 0.1))
    i90 = int(np.argmax(seg >= 0.9))
    t_r = (i90 - i10) * dt
    fpos = ff[: n // 2]
    mag = np.abs(H[: n // 2])
    mag = mag / mag[1] if mag[1] > 0 else mag
    idx = int(np.argmax(mag < 1.0 / math.sqrt(2.0)))
    B = float(fpos[idx]) if idx > 0 else float("nan")
    t = (np.arange(n) - n // 4) * dt
    return dict(t_s=t, step=seg_full(st, n), t_rise_s=t_r, f_Hz=fpos, mag_dB=20 * np.log10(np.maximum(mag, 1e-12)),
                B_sys_Hz=B, dt=dt, seg=seg, seg_t=(np.arange(seg.size) - 200) * dt)


def seg_full(st: np.ndarray, n: int) -> np.ndarray:
    """Normalised full step trace for plotting."""
    s = st - st[n // 4 - 10]
    span = st[3 * n // 4 - 10] - st[n // 4 - 10]
    return s / span if span != 0 else s


# --------------------------------------------------------------------------------------
# Master run
# --------------------------------------------------------------------------------------
def run_link(state: cfg.SystemState | None = None, phys: cp.PhysicsResult | None = None,
             nbits: int | None = None, sps: int | None = None, with_noise: bool = True,
             mc_bits: int = 200_000, with_ffe: bool = True, seed: int | None = None) -> SimResult:
    """Simulate one PRBS frame through the live link and return every result."""
    if state is None:
        state = cfg.default_state("B")
    state.validate()
    if phys is None:
        phys = cp.evaluate(state)
    nbits = int(nbits or state.nbits)
    sps = int(sps or state.sps)
    rng = np.random.default_rng(state.noise_seed if seed is None else seed)

    Rb = phys.Rb_Hz
    dt = 1.0 / (Rb * sps)
    n = nbits * sps

    bits = prbs11(nbits) if nbits >= 127 else prbs7(nbits)
    x_nrz = np.repeat(bits.astype(float), sps)

    chain = _chain(state, phys, n, dt)
    d = cfg.get_design(state.design)
    src = d.source

    # ---- transmitter ----
    # soften the ideal NRZ edges so the frame-periodic FFT does not ring
    x_soft = filt(x_nrz, _hermitian(_gaussian_lp(chain["fabs"], 0.08e-9), chain["ff"]))
    # drive-current waveform (same shape for both sources) and the optical waveform built
    # from the engine's mark and space levels, so the average stays exactly Pt_avg
    i_drv = phys.I0_mA + (phys.I1_mA - phys.I0_mA) * filt(x_soft, chain["H_tx"])
    i_drive = i_drv * 1e-3
    p_tx = phys.P0_W + (phys.P1_W - phys.P0_W) * filt(x_soft, chain["H_tx"])
    p_tx = np.clip(p_tx, 0.0, None)

    # ---- fibre ----
    att = 10.0 ** (-phys.L_total_dB / 10.0)
    p_rx = att * filt(p_tx, chain["H_fib"])

    # ---- receiver ----
    i_pd = phys.R_A_per_W * p_rx
    v_clean = filt(i_pd, chain["H_pd"] * chain["H_rx"]) * chain["Rf"]

    # ---- noise ----
    i_pd_filt = filt(i_pd, chain["H_pd"] * chain["H_rx"])
    sig = sigma_per_sample(phys, i_pd_filt) * chain["Rf"]      # volts at the TIA output
    if with_noise:
        v_noisy = v_clean + _noise_waveform(n, dt, chain, phys, state, sig, rng)
    else:
        v_noisy = v_clean.copy()

    # ---- CDR, threshold, decisions ----
    phase, openings = best_phase(v_noisy, bits, sps)
    v = sample_at(v_noisy, nbits, sps, phase)
    v_ref = sample_at(v_clean, nbits, sps, phase)
    sig_s = sample_at(sig, nbits, sps, phase)
    th_opt = optimal_threshold_samples(v_ref, bits, sig_s)
    th_mid = 0.5 * (float(v_ref[bits == 1].mean()) + float(v_ref[bits == 0].mean()))
    decisions = (v > th_opt).astype(np.int8)
    errors = int(np.sum(decisions != bits))

    # ---- BER estimates ----
    ber_theory = cp.ber_gaussian(phys.I_mark_A, phys.I_space_A,
                                 phys.sigma_mark_A, phys.sigma_space_A)
    ber_semi = ber_semi_analytic(v_ref, sig_s, th_opt)
    ber_mc, mc_err, mc_ci = monte_carlo_ber(v_ref, bits, sig_s, th_opt,
                                            n_bits=mc_bits, rng=rng)

    # ---- bandwidth bench ----
    sr = step_response(state, phys, n=max(4096, 4 * sps))

    # ---- Task 9 equaliser ----
    ffe = dict(enabled=False, taps=np.zeros(state.ffe_taps or 1), gain_dB=0.0)
    if with_ffe and state.ffe_taps in (3, 5):
        eq = ffe_mmse(v_ref, bits, state.ffe_taps)
        # the equaliser works on the zero-mean eye; rescale its output back to volts so the
        # noise, the threshold and the eye metrics are all compared in the same units
        scale = eq["amp_before"] / max(eq["amp_after"], 1e-12)
        z_v = eq["y_eq"] * scale + eq["level"]
        z_th = eq["threshold"] * scale + eq["level"]
        # the equaliser amplifies the noise as well as the signal: the output noise is the
        # input noise times the norm of the tap vector, so the SNR gain is the signal gain
        # divided by that noise gain
        noise_gain = math.sqrt(float(np.sum(eq["taps"] ** 2)))
        # z_v was rescaled back to volts, so the noise carries the same scale factor: the
        # output noise is sigma_in x ||w|| x scale
        sig_eq = np.full_like(z_v, float(np.mean(sig_s)) * noise_gain * scale)
        ber_eq = ber_semi_analytic(z_v, sig_eq, z_th)
        gain_db = eq["boost_dB"]
        ffe = dict(enabled=True, taps=eq["taps"], gain_dB=float(gain_db), ber=ber_eq,
                   noise_gain_db=float(20.0 * math.log10(max(noise_gain, 1e-12))),
                   eye_before=eq["eye_before_norm"], eye_after=eq["eye_after_norm"],
                   y_eq=z_v, threshold=z_th)

    eye = eye_metrics(v_noisy, bits, sps, dt, th_opt, phys.ER_linear,
                      clean=v_clean)

    return SimResult(
        design_key=state.design, nbits=nbits, sps=sps, Rb_Hz=Rb, dt_s=dt, bits=bits,
        t_s=np.arange(n) * dt, x_nrz=x_nrz, i_drive_A=i_drive, p_tx_W=p_tx, p_rx_W=p_rx,
        i_pd_A=i_pd, v_out_V=v_clean, v_noisy_V=v_noisy, decisions=decisions,
        phase_samples=phase, threshold_A=float(th_opt), threshold_opt_A=float(th_opt),
        threshold_mid_A=float(th_mid), errors=errors,
        eye=eye, ber_theory=float(ber_theory), ber_semi=float(ber_semi),
        ber_mc=float(ber_mc), mc_bits=int(v.size * int(math.ceil(mc_bits / v.size))),
        mc_ci95=float(mc_ci),
        sensitivity_semi_dBm=float("nan"), sensitivity_theory_dBm=float("nan"),
        t_rise_s=float(sr["t_rise_s"]), B_sys_Hz=float(sr["B_sys_Hz"]), ffe=ffe, phys=phys,
        meta=dict(step=sr, sig_s=sig_s, v_ref=v_ref, noise_rms=float(np.std(v_noisy - v_clean))),
    )


def ber_curve(state: cfg.SystemState, phys: cp.PhysicsResult | None = None,
              p_grid_dbm: np.ndarray | None = None, nbits: int | None = None,
              sps: int | None = None, mc_bits: int = 200_000,
              seed: int = 1234) -> dict:
    """BER versus average received power: theory, Monte-Carlo and semi-analytical.

    The noiseless dispersed waveform is simulated once at the nominal power and then
    scaled, which is exact here because the channel is linear up to the photodiode; the
    signal-dependent noise is re-evaluated at every power point.
    """
    if state is None:
        state = cfg.default_state("B")
    if phys is None:
        phys = cp.evaluate(state)
    if p_grid_dbm is None:
        p_grid_dbm = np.arange(-40.0, -14.0 + 0.001, 0.25)
    nbits = int(nbits or state.nbits)
    sps = int(sps or state.sps)

    sim = run_link(state, phys, nbits=nbits, sps=sps, with_noise=False, with_ffe=False)
    y_ref = sim.meta["v_ref"] / max(phys.Rf_ohm, 1.0)     # back to photocurrent (A)
    bits = sim.bits
    rng = np.random.default_rng(seed)

    th_ber, mc_ber, semi_ber = [], [], []
    mc_errs, mc_ci, mc_n = [], [], []
    for p_dbm in p_grid_dbm:
        scale = 10.0 ** ((p_dbm - phys.P_rx_dBm) / 10.0)
        y = y_ref * scale
        sig = sigma_per_sample(phys, y)
        th = optimal_threshold_samples(y, bits, sig)
        semi = ber_semi_analytic(y, sig, th)
        semi_ber.append(semi)
        # closed-form theory at this power with the live ER
        r = 1.0 / max(phys.ER_linear, 1.0)
        p_avg = 10.0 ** (p_dbm / 10.0) * 1e-3
        p1 = 2.0 * p_avg / (1.0 + r)
        i1, i0 = phys.R_A_per_W * p1, phys.R_A_per_W * r * p1
        s1 = math.sqrt(phys.noise.variances["thermal"] + phys.noise.variances["tia"]
                       + phys.noise.variances["dark"] + phys.noise.variances["ambient"]
                       + phys.noise.variances["emi"] + 2.0 * Q_E * i1 * phys.B_n_Hz)
        s0 = math.sqrt(phys.noise.variances["thermal"] + phys.noise.variances["tia"]
                       + phys.noise.variances["dark"] + phys.noise.variances["ambient"]
                       + phys.noise.variances["emi"] + 2.0 * Q_E * i0 * phys.B_n_Hz)
        th_ber.append(cp.ber_gaussian(i1, i0, s1, s0))
        if semi > 2e-6:
            p, err, ci = monte_carlo_ber(y, bits, sig, th, n_bits=mc_bits, rng=rng)
            mc_ber.append(p)
            mc_errs.append(err)
            mc_ci.append(ci)
            mc_n.append(int(y.size * int(math.ceil(mc_bits / y.size))))
        else:
            mc_ber.append(float("nan"))
            mc_errs.append(-1)
            mc_ci.append(float("nan"))
            mc_n.append(0)

    p_grid_dbm = np.asarray(p_grid_dbm, dtype=float)
    th_ber = np.asarray(th_ber, dtype=float)
    semi_ber = np.asarray(semi_ber, dtype=float)
    mc_ber = np.asarray(mc_ber, dtype=float)

    s_theory = sensitivity_from_curve(p_grid_dbm, th_ber)
    s_semi = sensitivity_from_curve(p_grid_dbm, semi_ber)
    return dict(p_dBm=p_grid_dbm, theory=th_ber, semi=semi_ber, mc=mc_ber,
                mc_errs=np.asarray(mc_errs), mc_ci95=np.asarray(mc_ci), mc_bits=np.asarray(mc_n),
                sens_theory_dBm=s_theory, sens_semi_dBm=s_semi,
                margin_semi_dB=phys.P_rx_dBm - s_semi if np.isfinite(s_semi) else float("nan"),
                isi_penalty_dB=(s_semi - s_theory) if np.isfinite(s_semi) and np.isfinite(s_theory) else float("nan"),
                phys=phys, bits=bits)


# --------------------------------------------------------------------------------------
# CLI entry point
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    for key in ("B", "A"):
        st = cfg.default_state(key)
        p = cp.evaluate(st)
        r = run_link(st, p, with_ffe=True)
        print(f"\n=== {p.design_label} ===")
        print(f"  P_rx = {p.P_rx_dBm:.2f} dBm, ER = {p.ER_dB:.2f} dB, L = {p.L_total_dB:.2f} dB")
        print(f"  CDR phase {r.phase_samples}/{r.sps} samples, threshold {r.threshold_A*1e6:.2f} uA")
        print(f"  eye height {r.eye['height']*1e6:.3f} uA, width {r.eye['width_ui']:.2f} UI, "
              f"Q {r.eye['q']:.1f}, DJ {r.eye['dj_ui']:.3f} UI, RJ {r.eye['rj_ui']:.4f} UI")
        print(f"  BER theory {r.ber_theory:.2e} | semi-analytic {r.ber_semi:.2e} | "
              f"Monte-Carlo {r.ber_mc:.2e} ({r.mc_bits} bits, +/-{r.mc_ci95:.1e})")
        print(f"  errors in one PRBS-11 frame: {r.errors}")
        print(f"  step response: t_r = {r.t_rise_s*1e9:.2f} ns, B_sys = {r.B_sys_Hz/1e6:.1f} MHz "
              f"(physics engine {p.B_sys_Hz/1e6:.1f} MHz)")
        if r.ffe.get("enabled"):
            print(f"  FFE {len(r.ffe['taps'])}-tap taps={np.round(r.ffe['taps'], 3)}, "
                  f"Q gain {r.ffe['gain_dB']:.2f} dB")
    cur = ber_curve(cfg.default_state("B"))
    print(f"\nBER curve: theory sensitivity {cur['sens_theory_dBm']:.2f} dBm, "
          f"semi-analytic {cur['sens_semi_dBm']:.2f} dBm, "
          f"ISI penalty {cur['isi_penalty_dB']:.2f} dB")
