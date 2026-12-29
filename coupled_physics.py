"""
coupled_physics.py
==================
Master physical coupling and analytical engine.

One function, :func:`evaluate`, takes a :class:`config.SystemState` - ambient
temperature, drive current, thermal resistance, age, bend radius and turn count,
splice geometry, connector contamination, fault position, reverse bias, TIA gain and
bandwidth, ambient light and EMI - and returns a :class:`PhysicsResult` holding every
derived quantity the rest of the project uses:

    junction temperature -> wavelength -> fibre attenuation -> received power
    drive current -> optical power -> extinction ratio -> eye levels
    wavelength + length -> modal and chromatic dispersion -> fibre bandwidth
    cascaded bandwidth -> rise time -> ISI
    temperature + bias + feedback network -> every noise variance -> Q -> BER
    -> receiver sensitivity (solved with brentq at BER = 1e-9) -> power margin

Nothing here is a static constant: every number is recomputed from the state on every
call, so the dashboard sliders move the physics, not a display label.

Noise bookkeeping follows [R7] Section 7: independent sources are added as variances
(sigma_tot^2 = sum sigma_i^2) and never as RMS values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import optimize, signal
from scipy.special import erfc

import config as cfg
from config import K_B, Q_E, T0_K, dbm, get_design, w_from_dbm

# --------------------------------------------------------------------------------------
# Gaussian OOK helpers
# --------------------------------------------------------------------------------------
SQRT2 = math.sqrt(2.0)


def q_function(x):
    """Gaussian tail probability Q(x) = 0.5 erfc(x / sqrt(2)); vectorised."""
    return 0.5 * erfc(np.asarray(x, dtype=float) / SQRT2)


def q_to_ber(q):
    """BER from Q-factor."""
    return float(q_function(q))


def ber_to_q(ber: float = 1e-9) -> float:
    """Q-factor that gives the requested BER (6.0 for 1e-9)."""
    lo, hi = 0.0, 12.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if q_to_ber(mid) > ber:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


Q_TARGET = ber_to_q(1e-9)   # 5.9978


# --------------------------------------------------------------------------------------
# Receiver transfer function (TIA loop + Bessel filter)
# --------------------------------------------------------------------------------------
def rx_transfer_function(f_hz: np.ndarray, Rf: float, Cf: float, C_T: float,
                         GBW: float, A0_dB: float, fc_bessel: float,
                         order: int = 4):
    """Complex receiver response normalised to unity at DC, plus the raw transimpedance.

    The transimpedance is the closed-loop response of a single-pole op-amp with gain A0
    and gain-bandwidth GBW loaded by C_T and fed back through Rf || Cf, exactly as in
    [R7.3] Eq. 15. The 4th-order Bessel filter is appended as the second factor.
    """
    s = 2j * np.pi * f_hz
    A0 = 10.0 ** (A0_dB / 20.0)
    A = A0 / (1.0 + s * A0 / (2.0 * np.pi * GBW))
    Zf = Rf / (1.0 + s * Rf * Cf)
    beta = (1.0 + s * Rf * Cf) / (1.0 + s * Rf * (Cf + C_T))
    Zt = Zf * A * beta / (1.0 + A * beta)
    b_num, a_den = signal.bessel(order, 2.0 * np.pi * fc_bessel, btype="low",
                                 analog=True, norm="mag")
    _, H_bes = signal.freqs(b_num, a_den, worN=2.0 * np.pi * f_hz)
    return (Zt * H_bes / Rf), Zt


def f3db(f_hz: np.ndarray, H: np.ndarray) -> float:
    """-3 dB frequency of a low-pass response sampled on f_hz."""
    mag = np.abs(H)
    if mag[0] <= 0:
        return float("nan")
    m = mag / mag[0]
    idx = np.argmax(m < 1.0 / math.sqrt(2.0))
    if idx == 0:
        return float(f_hz[0])
    return float(f_hz[idx])


@dataclass
class NoiseBudget:
    """Input-referred RMS noise currents (A) and the variances behind them."""

    shot_mark: float
    shot_space: float
    dark: float
    thermal: float
    tia: float
    rin_mark: float
    rin_space: float
    ambient: float
    emi: float
    total_mark: float
    total_space: float
    variances: dict = field(default_factory=dict)

    def dominant(self) -> str:
        """Name of the largest contributor to the mark-state variance."""
        return max(self.variances.items(), key=lambda kv: kv[1])[0]


# --------------------------------------------------------------------------------------
# Result container
# --------------------------------------------------------------------------------------
@dataclass
class PhysicsResult:
    # identity
    design_key: str
    design_label: str
    state: dict

    # thermal / electrical
    T_amb_K: float
    T_junction_C: float
    P_dissipated_W: float
    R_th_C_per_W: float
    lambda_nm: float
    dlam_dT_nm_per_C: float

    # transmitter
    I0_mA: float
    I1_mA: float
    I_avg_mA: float
    P1_W: float
    P0_W: float
    P_avg_W: float
    P_avg_dBm: float
    P_mark_W: float
    P_mark_dBm: float
    P_avg_physical_W: float
    ER_linear: float
    ER_dB: float
    B_T_Hz: float
    t_r_TX_s: float
    temp_factor_dB: float
    aging_factor_dB: float

    # fibre and cable plant
    alpha_dB_per_km: float
    L_fiber_dB: float
    L_bend_dB: float
    L_splice_total_dB: float
    L_splice_each_dB: float
    L_conn_total_dB: float
    L_conn_each_dB: float
    L_cut_dB: float
    L_allow_dB: float
    L_total_dB: float
    loss_breakdown: dict

    # link power
    P_rx_W: float
    P_rx_dBm: float

    # dispersion and bandwidth
    t_modal_s: float
    t_chrom_s: float
    B_F_Hz: float
    B_R_Hz: float
    B_n_Hz: float
    B_sys_Hz: float
    t_r_sys_s: float
    B_TIA_Hz: float

    # receiver
    R_A_per_W: float
    I_dark_A: float
    C_junction_F: float
    C_T_F: float
    Rf_ohm: float
    noise: NoiseBudget
    sigma_mark_A: float
    sigma_space_A: float

    # decision
    I_mark_A: float
    I_space_A: float
    I_threshold_opt_A: float
    I_threshold_mid_A: float
    Q_factor: float
    BER: float
    sensitivity_dBm: float
    sensitivity_ideal_dBm: float
    margin_dB: float
    margin_design_dB: float
    ER_penalty_dB: float
    saturation_Vpp: float
    saturation_limit_Vpp: float
    overload_V: float
    saturated: bool
    warnings: list
    link_status: str
    status_reason: str

    # convenience
    Rb_Hz: float
    Tb_s: float
    eye_opening_fraction: float

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("noise", None)
        d["noise"] = {
            "shot_mark_A": self.noise.shot_mark, "shot_space_A": self.noise.shot_space,
            "dark_A": self.noise.dark, "thermal_A": self.noise.thermal,
            "tia_A": self.noise.tia, "rin_mark_A": self.noise.rin_mark,
            "rin_space_A": self.noise.rin_space, "ambient_A": self.noise.ambient,
            "emi_A": self.noise.emi, "total_mark_A": self.noise.total_mark,
            "total_space_A": self.noise.total_space, "dominant": self.noise.dominant(),
        }
        return d


# --------------------------------------------------------------------------------------
# Component models
# --------------------------------------------------------------------------------------
def thermal_junction(state: cfg.SystemState, d: cfg.DesignSpec) -> tuple[float, float, float, float, float]:
    """Return (T_amb_K, T_j_C, P_diss_W, R_th, I_avg_mA)."""
    src = d.source
    if d.key == "A":
        I1 = float(state.I_drive_mA)
        I0 = I1 / (1.0 + max(state.mod_depth, 0.0))
    else:
        I0 = float(state.I_drive_mA)
        I1 = I0 * (1.0 + max(state.mod_depth, 0.0))
    I_avg_mA = 0.5 * (I0 + I1)
    Vf = src.Vf_V
    P_diss = I_avg_mA * 1e-3 * Vf
    R_th = src.R_th_C_per_W if state.R_th_C_per_W is None else float(state.R_th_C_per_W)
    T_amb_K = state.T_amb_C + T0_K
    Tj = state.T_amb_C + (R_th * P_diss if state.self_heating else 0.0)
    return T_amb_K, Tj, P_diss, R_th, I_avg_mA


def source_currents(state: cfg.SystemState, d: cfg.DesignSpec) -> tuple[float, float]:
    """Return (I0, I1) in mA for the design's drive convention."""
    if d.key == "A":
        I1 = float(state.I_drive_mA)
        I0 = I1 / (1.0 + max(state.mod_depth, 0.0))
    else:
        I0 = float(state.I_drive_mA)
        I1 = I0 * (1.0 + max(state.mod_depth, 0.0))
    return I0, I1


def source_levels(P_avg_W: float, ER_linear: float) -> tuple[float, float]:
    """Mark and space levels from the average power and the linear extinction ratio.

        P1 = (2 r / (r + 1)) P_avg        P0 = (2 / (r + 1)) P_avg        r = P1 / P0

    With r = 10^(ER_dB/10) this keeps the average exactly at P_avg wherever the ER sits, so
    the extinction ratio is charged once (through the eye levels and the noise) and the
    average power never drifts. Used by the engine, the simulator and every table.
    """
    r = max(float(ER_linear), 1.0)
    return 2.0 * r / (r + 1.0) * P_avg_W, 2.0 / (r + 1.0) * P_avg_W


def source_optical_power(state: cfg.SystemState, d: cfg.DesignSpec, Tj_C: float):
    """Thermally derated, age-derated average power and the derived eye levels.

    The average launched power is the primary anchor (half the datasheet mark figure, with
    the temperature and ageing factors applied); the mark and space levels then come from
    that average and the live extinction ratio, so P_avg is conserved exactly.
    Returns (P1, P0, P_avg, ER_linear, temp_factor, aging_factor).
    """
    src = d.source
    I0, I1 = source_currents(state, d)
    temp_factor = 10.0 ** (src.temp_coeff_dB_per_C * (Tj_C - 25.0) / 10.0)
    aging_factor = 10.0 ** (-src.aging_dB_per_yr * max(state.age_years, 0.0) / 10.0)
    P_avg = 0.5 * src.P_mark_W * temp_factor * aging_factor

    if d.key == "A":
        # LED: the pre-bias sets the extinction ratio directly (P0 = 0.1 P1 at 10 dB)
        ER_linear = max(I1 / max(I0, 1e-9), 1.0)
    else:
        # VCSEL: extinction ratio from the L-I curve, threshold growing with Tj
        Ith = src.I_th_mA * (1.0 + cfg.coupling("vcsel_dIth_dT") * (Tj_C - 25.0))
        P1_li = max(I1 - Ith, 0.0)
        P0_li = max(I0 - Ith, 0.0)
        ER_linear = min(P1_li / max(P0_li, 1e-4), 1e3)
        ER_linear = max(ER_linear, 1.0)

    P1, P0 = source_levels(P_avg, ER_linear)
    return P1, P0, P_avg, ER_linear, temp_factor, aging_factor


def tx_bandwidth(state: cfg.SystemState, d: cfg.DesignSpec, I_avg_mA: float) -> tuple[float, float]:
    """Source-limited modulation bandwidth and 10-90 % rise time (Hz, s).

    The LED bandwidth follows the sqrt(I) law of spontaneous-emission devices, anchored at
    the datasheet 117 MHz for the 60 mA peak drive. The VCSEL is driver limited here (its
    own 90 ps edges are negligible), and a stronger drive edge is faster.
    """
    src = d.source
    I0_mA, I1_mA = source_currents(state, d)
    I_peak_mA = I1_mA
    if d.key == "A":
        # LED modulation bandwidth grows as sqrt(I) up to the datasheet 117 MHz at 60 mA
        B = src.B_mod_Hz * math.sqrt(max(I_peak_mA, 1e-3) / src.I_ref_mA)
        B = min(B, 300e6)
        t_r = 0.35 / B
    else:
        # VCSEL: driver limited; a stronger drive edge is faster (t ~ 1/sqrt(I))
        t_drv = 1.5e-9 * math.sqrt(6.0 / max(I_avg_mA, 0.1))
        t_src = math.hypot(src.t_rise_s, 0.0)
        t_r = math.hypot(t_drv, t_src)
        B = 0.35 / t_r
    return B, t_r


def fiber_attenuation(state: cfg.SystemState, d: cfg.DesignSpec, lambda_nm: float) -> float:
    """Wavelength-dependent cabled attenuation in dB/km.

    Rayleigh scattering scales as lambda^-4; the rest of the cabled loss (jacket,
    microbending baseline) is treated as wavelength-flat. At 850 nm this reproduces the
    3.5 dB/km design value of [R4.2].
    """
    fib = d.fiber
    # the 3.5 dB/km cabled design value is applied at the source's own peak wavelength
    # (OM3 is specified across the 820-850 nm window), so the Rayleigh lambda^-4 term then
    # tracks the junction-temperature wavelength drift around that anchor
    anchor = d.source.peak_lambda_nm
    rayleigh = fib.alpha_850_dB_per_km * fib.rayleigh_fraction * (anchor / lambda_nm) ** 4
    baseline = fib.alpha_850_dB_per_km * (1.0 - fib.rayleigh_fraction)
    return rayleigh + baseline + max(state.microbend_dB_per_km, 0.0)


def bend_loss(state: cfg.SystemState, d: cfg.DesignSpec, lambda_nm: float) -> tuple[float, float]:
    """Macrobend loss for the whole route (dB) and per turn (dB).

    Model (calibrated engineering model, not a datasheet curve - see the Task 8
    discussion): above the Snyder-Love critical radius Rc = a/Delta the excess loss per
    turn decays exponentially with the normalised radius u = R_bend/Rc; below Rc the
    guided field escapes geometrically and the loss follows u^-3. The (lambda/850)^2
    factor carries the known growth of bend loss with wavelength.
    """
    fib = d.fiber
    Rc = fib.R_critical_mm
    u = max(float(state.R_bend_mm), 1e-3) / Rc
    Lc = cfg.coupling("bend_calibration") * (lambda_nm / 850.0) ** 2
    s = cfg.coupling("bend_tail_slope")
    m = cfg.coupling("bend_steep_power")
    if u >= 1.0:
        per_turn = Lc * math.exp(-(u - 1.0) / s)
    else:
        per_turn = Lc * u ** (-m)
    return per_turn * max(int(state.N_turns), 0), per_turn


def splice_loss(state: cfg.SystemState, d: cfg.DesignSpec) -> float:
    """Loss of one splice from lateral offset, tilt, air gap and Fresnel reflection.

    Lateral offset uses the exact overlap area of two offset circles of radius a
    (uniform multimode illumination). Tilt uses the overlap of the angular acceptance
    cones (half-angle asin(NA/n1)). The gap term accounts for beam expansion over the
    air gap. Fresnel reflection is computed for the actual medium in the gap, so the
    index-matching gel removes it.
    """
    fib = d.fiber
    a_um = fib.core_radius_um
    dx = abs(float(state.splice_dx_um))
    x = min(dx / (2.0 * a_um), 1.0)
    if x >= 1.0:
        eta_dx = 1e-9
    else:
        eta_dx = (2.0 / math.pi) * (math.acos(x) - x * math.sqrt(max(1.0 - x * x, 0.0)))
    theta_c_deg = math.degrees(math.asin(min(fib.NA / fib.n1, 1.0)))
    eta_theta = max(0.0, 1.0 - abs(float(state.splice_dtheta_deg)) / (2.0 * theta_c_deg))
    gap = max(float(state.splice_gap_um), 0.0)
    eta_gap = 1.0 / (1.0 + (gap * fib.NA / (2.0 * a_um)) ** 2)
    n_medium = 1.46 if state.index_gel else 1.0
    R_fres = ((fib.n1 - n_medium) / (fib.n1 + n_medium)) ** 2
    eta_fres = (1.0 - R_fres) ** 2
    eta = max(eta_dx * eta_theta * eta_gap * eta_fres, 1e-12)
    return -10.0 * math.log10(eta) + cfg.coupling("splice_intrinsic")


def connector_loss(state: cfg.SystemState, d: cfg.DesignSpec) -> float:
    """Loss of one mated connector pair (dB)."""
    mech = d.mechanical
    tol = max(0.0, min(float(state.conn_tolerance), 1.0))
    return mech.conn_factory_dB + mech.conn_tolerance_dB * tol + max(state.conn_contam_dB, 0.0)


def cut_loss(state: cfg.SystemState, d: cfg.DesignSpec) -> float:
    """Loss injected by the cable fault (dB)."""
    mech = d.mechanical
    mode = state.fault_mode
    if mode == "healthy":
        return 0.0
    if mode == "crack":
        return float(max(state.crack_loss_dB, 0.0))
    # full cut: catastrophic air gap plus Fresnel at the two broken end faces
    n1 = d.fiber.n1
    R_fres = ((n1 - 1.0) / (n1 + 1.0)) ** 2
    return mech.cut_loss_dB - 10.0 * math.log10((1.0 - R_fres) ** 2)


def pin_capacitance(state: cfg.SystemState, d: cfg.DesignSpec) -> float:
    """Junction capacitance versus reverse bias: C(V) = C0 / sqrt(1 + V/Vj)."""
    rx = d.receiver
    C0 = rx.Cj_pF_at_5V * math.sqrt(1.0 + 5.0 / rx.V_junction) * 1e-12
    return C0 / math.sqrt(1.0 + max(state.V_rev_V, 0.0) / rx.V_junction)


def responsivity(d: cfg.DesignSpec, lambda_nm: float) -> float:
    """Wavelength-dependent silicon responsivity, anchored at 0.45 A/W at 850 nm."""
    rx = d.receiver
    # quantum-efficiency envelope of a silicon PIN: broad peak near 880 nm
    qe = math.exp(-((lambda_nm - 820.0) / 350.0) ** 2)
    qe_ref = math.exp(-((850.0 - 820.0) / 350.0) ** 2)
    return rx.R_A_per_W * (lambda_nm / 850.0) * (qe / qe_ref)


def dark_current(state: cfg.SystemState, d: cfg.DesignSpec) -> float:
    """Dark current with the textbook 2^((T-25)/10) doubling every 10 K."""
    return d.receiver.Id_nA_max * 1e-9 * 2.0 ** ((state.T_amb_C - 25.0) / 10.0)


def receiver_noise(state: cfg.SystemState, d: cfg.DesignSpec, I_mark: float, I_space: float,
                   B_n: float, var_thermal: float, var_tia: float, var_dark: float,
                   var_ambient: float, var_emi: float):
    """Independent noise variances referred to the photocurrent (A^2).

    The signal-independent terms (thermal, TIA, dark, ambient, EMI) are integrated
    numerically over the actual receiver response in :func:`evaluate`; the
    signal-dependent terms (shot noise of each level, RIN of each level) are added here.
    """
    RIN = 10.0 ** (d.source.RIN_dB_per_Hz / 10.0)
    var = {
        "shot_mark": 2.0 * Q_E * max(I_mark, 0.0) * B_n,
        "shot_space": 2.0 * Q_E * max(I_space, 0.0) * B_n,
        "dark": var_dark,
        "thermal": var_thermal,
        "tia": var_tia,
        "rin_mark": (max(I_mark, 0.0) ** 2) * RIN * B_n,
        "rin_space": (max(I_space, 0.0) ** 2) * RIN * B_n,
        "ambient": var_ambient,
        "emi": var_emi,
    }
    total_mark = math.sqrt(var["shot_mark"] + var["dark"] + var["thermal"] + var["tia"]
                           + var["rin_mark"] + var["ambient"] + var["emi"])
    total_space = math.sqrt(var["shot_space"] + var["dark"] + var["thermal"] + var["tia"]
                            + var["rin_space"] + var["ambient"] + var["emi"])
    nb = NoiseBudget(
        shot_mark=math.sqrt(var["shot_mark"]), shot_space=math.sqrt(var["shot_space"]),
        dark=math.sqrt(var["dark"]), thermal=math.sqrt(var["thermal"]),
        tia=math.sqrt(var["tia"]), rin_mark=math.sqrt(var["rin_mark"]),
        rin_space=math.sqrt(var["rin_space"]), ambient=math.sqrt(var["ambient"]),
        emi=math.sqrt(var["emi"]), total_mark=total_mark, total_space=total_space,
        variances=var,
    )
    return nb


# --------------------------------------------------------------------------------------
# Analytical BER, thresholds and sensitivity
# --------------------------------------------------------------------------------------
def ber_gaussian(I_mark: float, I_space: float, s_mark: float, s_space: float,
                 threshold: float | None = None) -> float:
    """Gaussian OOK BER, with the optimal (equal-error-probability) threshold by default."""
    if I_mark <= I_space:
        return 0.5
    th = optimal_threshold(I_mark, I_space, s_mark, s_space) if threshold is None else threshold
    p1 = float(q_function((I_mark - th) / max(s_mark, 1e-30)))
    p0 = float(q_function((th - I_space) / max(s_space, 1e-30)))
    return 0.5 * (p1 + p0)


def optimal_threshold(I_mark: float, I_space: float, s_mark: float, s_space: float) -> float:
    """Threshold where the two conditional error probabilities are equal.

    Solves sigma1 exp(-(I1-th)^2/2 sigma1^2) = sigma0 exp(-(th-I0)^2/2 sigma0^2) by
    Brent's method on [I0, I1]; falls back to the midpoint if the solve fails.
    """
    mid = 0.5 * (I_mark + I_space)
    if I_mark <= I_space:
        return mid
    def f(th):
        a = (I_mark - th) / max(s_mark, 1e-30)
        b = (th - I_space) / max(s_space, 1e-30)
        return math.log(max(s_mark, 1e-30)) - 0.5 * a * a - math.log(max(s_space, 1e-30)) + 0.5 * b * b
    lo = I_space + 1e-12 * max(I_mark, 1e-12)
    hi = I_mark - 1e-12 * max(I_mark, 1e-12)
    try:
        if f(lo) * f(hi) > 0:
            return mid
        return float(optimize.brentq(f, lo, hi, xtol=1e-18, rtol=1e-12, maxiter=200))
    except (ValueError, RuntimeError):
        return mid


def sensitivity_dbm(state: cfg.SystemState, d: cfg.DesignSpec, R_A_per_W: float,
                    B_n: float, var_fixed: float, ER_linear: float,
                    target_ber: float = 1e-9) -> float:
    """Average received power (dBm) at which BER = target, solved with brentq.

    P1 = 2 P_avg / (1 + r) with r = P0/P1 = 1/ER, so the extinction ratio is included.
    ``var_fixed`` is the signal-independent noise variance integrated over the receiver
    response (thermal + TIA + dark + ambient + EMI).
    """
    RIN = 10.0 ** (d.source.RIN_dB_per_Hz / 10.0)
    r = 1.0 / max(ER_linear, 1.0)
    q_t = ber_to_q(target_ber)
    var_fixed = float(var_fixed)

    def q_of(p_avg_w: float) -> float:
        p1, p0 = source_levels(p_avg_w, ER_linear)
        i1 = R_A_per_W * p1
        i0 = R_A_per_W * p0
        s1 = math.sqrt(var_fixed + 2.0 * Q_E * i1 * B_n + i1 * i1 * RIN * B_n)
        s0 = math.sqrt(var_fixed + 2.0 * Q_E * i0 * B_n + i0 * i0 * RIN * B_n)
        return (i1 - i0) / (s1 + s0)

    lo, hi = 1e-12, 1e-2      # W
    try:
        f_lo, f_hi = q_of(lo) - q_t, q_of(hi) - q_t
        if f_lo * f_hi > 0:
            # monotone fallback: bisect in log space
            for _ in range(200):
                mid = math.sqrt(lo * hi)
                if q_of(mid) > q_t:
                    hi = mid
                else:
                    lo = mid
            return dbm(math.sqrt(lo * hi))
        p = float(optimize.brentq(lambda x: q_of(x) - q_t, lo, hi, xtol=1e-20, maxiter=300))
        return dbm(p)
    except (ValueError, RuntimeError):
        return float("nan")


# --------------------------------------------------------------------------------------
# Master evaluation
# --------------------------------------------------------------------------------------
def evaluate(state: cfg.SystemState) -> PhysicsResult:
    """Evaluate every coupled quantity for one :class:`config.SystemState`."""
    state.validate()
    d = get_design(state.design)
    src, fib, rx, mech = d.source, d.fiber, d.receiver, d.mechanical

    Rb = float(state.Rb_Mbps) * 1e6
    Tb = 1.0 / Rb

    # ---- thermal and electrical chain ------------------------------------------------
    T_amb_K, Tj, P_diss, R_th, I_avg = thermal_junction(state, d)
    dlam = src.dlam_dT_nm_per_C
    lambda_nm = src.peak_lambda_nm + dlam * (Tj - 25.0)
    I0, I1 = source_currents(state, d)

    # ---- transmitter optical power ---------------------------------------------------
    P1, P0, P_avg, ER_linear, temp_factor, aging_factor = source_optical_power(state, d, Tj)
    # LOCKED CONVENTION: the average launched power is the anchor and the eye levels are
    # derived from it and the extinction ratio (see config.py and source_levels)
    P_avg_physical = P_avg
    ER_dB = 10.0 * math.log10(max(ER_linear, 1.0 + 1e-9))
    B_T, t_r_TX = tx_bandwidth(state, d, I_avg)

    # ---- fibre and cable plant -------------------------------------------------------
    alpha = fiber_attenuation(state, d, lambda_nm)
    L_fiber = alpha * float(state.L_km)   # dB = dB/km x km
    L_bend, per_turn = bend_loss(state, d, lambda_nm)
    L_spl_each = splice_loss(state, d)
    L_spl_total = L_spl_each * max(int(state.n_splices), 0)
    L_conn_each = connector_loss(state, d)
    L_conn_total = L_conn_each * max(int(state.n_connectors), 0)
    L_cut = cut_loss(state, d)
    # the ageing allowance is a reserve that is consumed as the age slider derates P_t
    age_reserve = max(0.0, mech.age_allowance_dB - src.aging_dB_per_yr * max(state.age_years, 0.0))
    L_allow = age_reserve + mech.repair_splice_allowance_dB + mech.bend_temp_allowance_dB
    L_total = L_fiber + L_bend + L_spl_total + L_conn_total + L_cut + L_allow

    P_rx = P_avg * 10.0 ** (-L_total / 10.0)
    P_rx_dBm = dbm(P_rx)

    loss_breakdown = {
        "Fibre attenuation (%.2f dB/km)" % alpha: L_fiber,
        "Macrobending (%d turn%s)" % (int(state.N_turns), "" if int(state.N_turns) == 1 else "s"): L_bend,
        "Splices (%d)" % int(state.n_splices): L_spl_total,
        "Connectors (%d pairs)" % int(state.n_connectors): L_conn_total,
        "Cable fault": L_cut,
        "Ageing reserve": age_reserve,
        "Repair splices": mech.repair_splice_allowance_dB,
        "Bend / temperature reserve": mech.bend_temp_allowance_dB,
    }

    # ---- dispersion and bandwidth -----------------------------------------------------
    L_km = float(state.L_km)
    BW_modal = (fib.OFL_MHz_km if d.key == "A" else fib.EMB_MHz_km) * 1e6   # Hz.km
    t_modal = 0.44 * L_km / BW_modal   # 0.44 / (BW_per_km / L), seconds
    t_chrom = fib.D_ps_per_nm_km * 1e-12 * src.spectral_width_nm * L_km
    t_fiber = math.hypot(t_modal, t_chrom)
    B_F = 0.35 / t_fiber if t_fiber > 0 else 1e15

    C_j = pin_capacitance(state, d)
    C_T = C_j + (rx.Cin_pF + rx.Cstray_pF) * 1e-12
    Rf = float(state.Rf_kohm) * 1e3
    Cf = rx.Cf_pF * 1e-12
    # the TIA-bandwidth slider selects the amplifier class: derive the GBW that gives
    # the requested TIA bandwidth with the *reference* input capacitance, then let the
    # live C_T(V_rev) shift the real bandwidth around it
    C_T_ref = (rx.Cj_pF_at_5V + rx.Cin_pF + rx.Cstray_pF) * 1e-12
    GBW = 2.0 * math.pi * Rf * C_T_ref * (float(state.B_TIA_MHz) * 1e6) ** 2

    f = np.linspace(1e3, 5e9, 120001)
    H_rx, Zt = rx_transfer_function(f, Rf, Cf, C_T, GBW, rx.A0_dB, rx.bessel_fc_Hz, rx.bessel_order)
    H2 = np.abs(H_rx) ** 2
    df = f[1] - f[0]
    B_R = f3db(f, H_rx)
    B_n = float(np.sum(H2) * df)
    B_TIA_live = f3db(f, Zt)

    # receiver rise time including the photodiode, then the cascaded system bandwidth
    t_rx_tot = math.sqrt(rx.t_pd_s ** 2 + (0.35 / B_R) ** 2) if B_R > 0 else rx.t_pd_s
    B_R_eff = 0.35 / t_rx_tot
    B_sys = 1.0 / math.sqrt(1.0 / B_T ** 2 + 1.0 / B_F ** 2 + 1.0 / B_R_eff ** 2)
    t_r_sys = 0.35 / B_sys

    # ---- receiver levels and noise -----------------------------------------------------
    R = responsivity(d, lambda_nm)
    I_dark = dark_current(state, d)
    att = 10.0 ** (-L_total / 10.0)
    I_mark = R * P1 * att          # photocurrent of the RECEIVED mark level
    I_space = R * P0 * att         # photocurrent of the RECEIVED space level
    # signal-independent noise variances, integrated over the real receiver response
    var_thermal = 4.0 * K_B * T_amb_K * B_n / Rf
    var_tia = float(np.sum(((rx.en_V_per_rtHz / Rf) ** 2
                            + (2.0 * math.pi * f * (C_T + Cf) * rx.en_V_per_rtHz) ** 2) * H2) * df)
    var_dark = 2.0 * Q_E * I_dark * B_n
    var_ambient = (2.0 * Q_E * R * max(state.ambient_light_uW, 0.0) * 1e-6 * B_n)
    var_emi = (max(state.emi_index, 0.0) * cfg.coupling("emi_noise_full_scale")) ** 2
    var_fixed = var_thermal + var_tia + var_dark + var_ambient + var_emi
    noise = receiver_noise(state, d, I_mark, I_space, B_n, var_thermal, var_tia,
                           var_dark, var_ambient, var_emi)

    s1, s0 = noise.total_mark, noise.total_space
    th_opt = optimal_threshold(I_mark, I_space, s1, s0)
    th_mid = 0.5 * (I_mark + I_space)
    Q = (I_mark - I_space) / (s1 + s0) if (s1 + s0) > 0 else 0.0
    BER = 0.5 * (float(q_function((I_mark - th_opt) / max(s1, 1e-30)))
                 + float(q_function((th_opt - I_space) / max(s0, 1e-30))))

    sens = sensitivity_dbm(state, d, R, B_n, var_fixed, ER_linear)
    sens_ideal = sensitivity_dbm(state, d, R, B_n, var_fixed, 1e6)
    margin = P_rx_dBm - sens
    margin_design = P_rx_dBm - d.sensitivity_ref_dBm
    er_penalty = sens - sens_ideal

    # ---- TIA saturation check: the OPA858 swings 2.5 Vpp ----
    sat_vpp = (I_mark - I_space) * Rf
    # worst case is the shortest possible link: connectors and allowances only
    att_overload = 10.0 ** (-(L_conn_total + L_allow) / 10.0)
    overload_v = R * P1 * att_overload * Rf
    sat_peak = overload_v
    sat_limit = 2.5
    saturated = bool(sat_peak > sat_limit)

    # ---- engineering warnings -----------------------------------------------------
    warnings: list[str] = []
    safe_bend = cfg.coupling("mechanical_safe_bend_radius")
    if float(state.R_bend_mm) < safe_bend:
        warnings.append(
            f"Bend radius {state.R_bend_mm:.1f} mm is below the {safe_bend:.0f} mm mechanical "
            f"minimum - the glass can break long before the optical loss shows up")
    if float(state.R_bend_mm) < d.fiber.R_critical_mm:
        warnings.append(
            f"Bend radius {state.R_bend_mm:.1f} mm is below the optical critical radius "
            f"Rc = {d.fiber.R_critical_mm:.2f} mm - radiation loss is now steep")
    if saturated:
        warnings.append(
            f"TIA output reaches {sat_peak:.2f} V on a short link against the {sat_limit:.1f} V "
            f"OPA858 swing - the receiver saturates; reduce Rf or add attenuation")
    if d.key == "B" and I0 < src.I_th_mA * (1.0 + cfg.coupling("vcsel_dIth_dT") * (Tj - 25.0)):
        warnings.append("VCSEL bias is below threshold: the laser turns off every space "
                        "(turn-on delay, pattern-dependent jitter)")
    if state.fault_mode == "cut":
        warnings.append(f"Full fibre cut at {state.z_cut_m:.0f} m - no downstream signal")
    if margin_design < 3.0 and state.fault_mode == "healthy":
        warnings.append(f"Design margin {margin_design:.1f} dB is below the 3 dB rule")

    # ---- link status -------------------------------------------------------------------
    if state.fault_mode == "cut":
        status, reason = "LINK DOWN (CUT)", f"catastrophic break at {state.z_cut_m:.0f} m"
    elif margin < 0.0 or BER > 1e-9:
        status, reason = "LINK DOWN", "BER above 1e-9 at the operating point"
    elif margin < 3.0:
        status, reason = "DEGRADED", f"margin {margin:.1f} dB below the 3 dB rule"
    else:
        status, reason = "PASS", f"margin {margin:.1f} dB at BER {BER:.1e}"

    # fraction of the eye still open after a 3-sigma noise band on each rail
    eye_open = 0.0
    if I_mark > I_space:
        eye_open = max(0.0, min(1.0, (I_mark - I_space - 3.0 * (s1 + s0)) / (I_mark - I_space)))

    return PhysicsResult(
        design_key=d.key, design_label=d.label, state=state.__dict__.copy(),
        T_amb_K=T_amb_K, T_junction_C=Tj, P_dissipated_W=P_diss, R_th_C_per_W=R_th,
        lambda_nm=lambda_nm, dlam_dT_nm_per_C=dlam,
        I0_mA=I0, I1_mA=I1, I_avg_mA=I_avg, P1_W=P1, P0_W=P0, P_avg_W=P_avg,
        P_avg_dBm=dbm(P_avg), P_mark_W=P1, P_mark_dBm=dbm(P1),
        P_avg_physical_W=P_avg_physical, ER_linear=ER_linear, ER_dB=ER_dB,
        B_T_Hz=B_T, t_r_TX_s=t_r_TX, temp_factor_dB=10.0 * math.log10(temp_factor),
        aging_factor_dB=10.0 * math.log10(aging_factor),
        alpha_dB_per_km=alpha, L_fiber_dB=L_fiber, L_bend_dB=L_bend,
        L_splice_total_dB=L_spl_total, L_splice_each_dB=L_spl_each,
        L_conn_total_dB=L_conn_total, L_conn_each_dB=L_conn_each, L_cut_dB=L_cut,
        L_allow_dB=L_allow, L_total_dB=L_total, loss_breakdown=loss_breakdown,
        P_rx_W=P_rx, P_rx_dBm=P_rx_dBm,
        t_modal_s=t_modal, t_chrom_s=t_chrom, B_F_Hz=B_F, B_R_Hz=B_R, B_n_Hz=B_n,
        B_sys_Hz=B_sys, t_r_sys_s=t_r_sys, B_TIA_Hz=B_TIA_live,
        R_A_per_W=R, I_dark_A=I_dark, C_junction_F=C_j, C_T_F=C_T, Rf_ohm=Rf,
        noise=noise, sigma_mark_A=s1, sigma_space_A=s0,
        I_mark_A=I_mark, I_space_A=I_space, I_threshold_opt_A=th_opt,
        I_threshold_mid_A=th_mid, Q_factor=Q, BER=BER, sensitivity_dBm=sens,
        sensitivity_ideal_dBm=sens_ideal, margin_dB=margin, margin_design_dB=margin_design,
        ER_penalty_dB=er_penalty, saturation_Vpp=float(sat_vpp),
        saturation_limit_Vpp=sat_limit, overload_V=float(overload_v),
        saturated=saturated, warnings=warnings,
        link_status=status, status_reason=reason,
        Rb_Hz=Rb, Tb_s=Tb, eye_opening_fraction=eye_open,
    )


def datasheet_state(state: cfg.SystemState) -> cfg.SystemState:
    """The same link evaluated at the datasheet reference condition.

    T_amb = 25 C, age = 0 and self-heating switched off, i.e. T_j = 25 C. This is the basis on
    which the locked budget (7.6 dB, Pt_avg, Pr_avg, -32.0 dBm sensitivity) is stated, so the
    hand budget and the live engine agree to the digit at the reference point.
    """
    return state.copy(T_amb_C=25.0, age_years=0.0, self_heating=False)


def evaluate_reference(state: cfg.SystemState) -> PhysicsResult:
    """Evaluate at the datasheet reference condition (see :func:`datasheet_state`)."""
    return evaluate(datasheet_state(state))


def evaluate_both(state: cfg.SystemState) -> dict[str, PhysicsResult]:
    """Evaluate the same physical conditions for Design A and Design B."""
    out = {}
    for key in ("A", "B"):
        s = state.copy(design=key,
                       I_drive_mA=get_design(key).source.I_bias_default_mA,
                       mod_depth=get_design(key).source.mod_depth_default,
                       R_th_C_per_W=get_design(key).source.R_th_C_per_W)
        out[key] = evaluate(s)
    return out


# --------------------------------------------------------------------------------------
# Route geometry helpers: power profile, events, OTDR trace
# --------------------------------------------------------------------------------------
def route_events(state: cfg.SystemState, d: cfg.DesignSpec) -> list[dict]:
    """Ordered list of events along the cable: (z_m, kind, loss_dB, label)."""
    L = float(state.L_km) * 1000.0
    events = [dict(z=0.0, kind="connector", loss=connector_loss(state, d),
                   label="Connector 1 (ST pair)")]
    n_spl = max(int(state.n_splices), 0)
    for k in range(n_spl):
        z = L * (k + 1) / (n_spl + 1)
        events.append(dict(z=z, kind="splice", loss=splice_loss(state, d),
                           label=f"Splice {k + 1}"))
    if int(state.N_turns) > 0 and state.R_bend_mm > 0:
        per_turn = bend_loss(state, d, d.source.peak_lambda_nm)[1]
        events.append(dict(z=min(max(float(state.z_bend_m), 0.0), L), kind="bend",
                           loss=per_turn * int(state.N_turns),
                           label=f"Macrobend ({int(state.N_turns)} x {state.R_bend_mm:.1f} mm)"))
    if state.fault_mode != "healthy":
        events.append(dict(z=min(max(float(state.z_cut_m), 0.0), L),
                           kind="cut" if state.fault_mode == "cut" else "crack",
                           loss=cut_loss(state, d),
                           label="Full cut" if state.fault_mode == "cut" else "Partial crack"))
    events.append(dict(z=L, kind="connector", loss=connector_loss(state, d),
                       label="Connector 2 (ST pair)"))
    events.sort(key=lambda e: e["z"])
    return events


def power_profile(state: cfg.SystemState, d: cfg.DesignSpec, phys: PhysicsResult | None = None,
                  n_points: int = 600) -> dict:
    """Optical power and cumulative loss along the route, for the 3D tube and the OTDR.

    Returns dict with z (m), power_dBm, cumulative_loss_dB, event label per point, and
    the event list. After a full cut the downstream power collapses to the noise floor.
    """
    if phys is None:
        phys = evaluate(state)
    L = float(state.L_km) * 1000.0
    z = np.linspace(0.0, L, int(n_points))
    alpha = phys.alpha_dB_per_km / 1000.0     # dB per metre
    events = route_events(state, d)
    power = np.full_like(z, phys.P_avg_dBm)
    cum = np.zeros_like(z)
    label = np.array(["Normal"] * z.size, dtype=object)
    for e in events:
        mask = z >= e["z"]
        cum[mask] += e["loss"]
        near = np.abs(z - e["z"]) <= max(L / 400.0, 0.5)
        label[near] = e["kind"].capitalize()
        if e["kind"] == "cut":
            label[z >= e["z"]] = "Cut"
    cum += alpha * z
    power = phys.P_avg_dBm - cum
    if state.fault_mode == "cut":
        z_cut = min(max(float(state.z_cut_m), 0.0), L)
        power[z > z_cut] = -120.0
    return dict(z=z, power_dBm=power, cumulative_loss_dB=cum, event_label=label,
                events=events, alpha_dB_per_km=phys.alpha_dB_per_km,
                P_launch_dBm=phys.P_avg_dBm, L_m=L)


def otdr_trace(state: cfg.SystemState, d: cfg.DesignSpec, phys: PhysicsResult | None = None,
               n_points: int = 900, backscatter_dB: float = -68.0,
               noise_floor_dBm: float = -80.0) -> dict:
    """Simulated OTDR trace: backscattered power versus distance.

    The trace falls at twice the fibre attenuation (round trip), steps down at every
    loss event, shows Fresnel spikes at connectors and at a break, and hits the noise
    floor past a full cut.
    """
    if phys is None:
        phys = evaluate(state)
    L = float(state.L_km) * 1000.0
    z = np.linspace(0.0, L, int(n_points))
    events = route_events(state, d)
    alpha = phys.alpha_dB_per_km / 1000.0
    trace = phys.P_avg_dBm + backscatter_dB - 2.0 * alpha * z
    refl = []
    for e in events:
        mask = z >= e["z"]
        trace[mask] -= 2.0 * e["loss"]
        if e["kind"] == "connector":
            refl.append(dict(z=e["z"], height_dB=14.0, label="Connector Fresnel"))
        elif e["kind"] == "cut":
            refl.append(dict(z=e["z"], height_dB=26.0, label="Break Fresnel"))
        elif e["kind"] == "crack":
            refl.append(dict(z=e["z"], height_dB=8.0, label="Crack reflection"))
    if state.fault_mode == "cut":
        z_cut = min(max(float(state.z_cut_m), 0.0), L)
        trace[z > z_cut] = noise_floor_dBm - 5.0
    return dict(z=z, trace_dBm=np.maximum(trace, noise_floor_dBm - 10.0),
                reflections=refl, noise_floor_dBm=noise_floor_dBm)


# --------------------------------------------------------------------------------------
# Self-check when run directly
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    for key in ("A", "B"):
        st = cfg.default_state(key)
        p = evaluate(st)
        print(f"\n=== {p.design_label} ===")
        print(f"T_j = {p.T_junction_C:.1f} C, lambda = {p.lambda_nm:.2f} nm")
        print(f"P_avg = {p.P_avg_dBm:.2f} dBm, ER = {p.ER_dB:.2f} dB")
        print(f"alpha = {p.alpha_dB_per_km:.3f} dB/km, L_total = {p.L_total_dB:.2f} dB")
        print(f"P_rx = {p.P_rx_dBm:.2f} dBm")
        print(f"B_T = {p.B_T_Hz/1e6:.1f} MHz, B_F = {p.B_F_Hz/1e6:.1f} MHz, "
              f"B_R = {p.B_R_Hz/1e6:.1f} MHz, B_sys = {p.B_sys_Hz/1e6:.1f} MHz")
        print(f"t_sys = {p.t_r_sys_s*1e9:.2f} ns (reference {get_design(key).t_sys_ref_ns:.2f} ns)")
        print(f"noise: shot {p.noise.shot_mark*1e9:.2f}, dark {p.noise.dark*1e9:.3f}, "
              f"thermal {p.noise.thermal*1e9:.2f}, TIA {p.noise.tia*1e9:.2f}, "
              f"RIN {p.noise.rin_mark*1e9:.3f} nA -> total {p.sigma_mark_A*1e9:.2f} nA")
        print(f"Bn = {p.B_n_Hz/1e6:.1f} MHz (reference 81.5), sigma ref 35.6 nA")
        print(f"Q = {p.Q_factor:.1f}, BER = {p.BER:.3e}")
        print(f"sensitivity = {p.sensitivity_dBm:.2f} dBm "
              f"(reference {get_design(key).sensitivity_ref_dBm:.1f}), margin = {p.margin_dB:.1f} dB")
        print(f"status: {p.link_status} - {p.status_reason}")
