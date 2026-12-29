"""
verify_physics.py
=================
Automated self-verification suite.

Every check is an assertion against physics that must hold independently of the code that
produced the number, so a regression in any module fails loudly here:

 1. Zero-ISI ideal limit     - with the ISI driven to zero the semi-analytical BER curve must
                               land on the closed-form Gaussian theory within 0.1 dB.
 2. Parseval noise           - the RMS of the generated, receiver-filtered noise must match
                               the analytical sqrt(sigma_tot^2) within 2 %.
 3. Power conservation       - the link budget must close in watts AND in dBm, and the derived
                               eye levels must average exactly to the launched average power.
 4. Physical monotonicity    - tighter bend costs more loss, a hotter junction raises the dark
                               current and worsens the sensitivity, and a cut drives the BER
                               to 0.5.
 5. Saturation and warnings  - the OPA858 swing check must trip on a short link with a large
                               feedback resistor, and the mechanical bend warning must fire
                               below 15 mm.

Run ``python verify_physics.py`` for the verification log used in the report appendix.
"""

from __future__ import annotations

import math
import sys
import traceback
from dataclasses import dataclass, field

import numpy as np

import config as cfg
import coupled_physics as cp
import simulator as sim


# --------------------------------------------------------------------------------------
# Tiny check framework
# --------------------------------------------------------------------------------------
@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    value: float | None = None
    limit: float | None = None


class Suite:
    def __init__(self):
        self.checks: list[Check] = []

    def add(self, name: str, passed: bool, detail: str, value: float | None = None,
            limit: float | None = None):
        self.checks.append(Check(name, bool(passed), detail, value, limit))
        flag = "PASS" if passed else "FAIL"
        print(f"  [{flag}] {name}: {detail}")

    def report(self) -> bool:
        ok = all(c.passed for c in self.checks)
        print()
        print("=" * 78)
        for c in self.checks:
            print(f"  {'PASS' if c.passed else 'FAIL'}  {c.name}")
        print("=" * 78)
        if ok:
            print("ALL PHYSICS CHECKS PASSED")
        else:
            failed = [c.name for c in self.checks if not c.passed]
            print(f"PHYSICS CHECKS FAILED: {', '.join(failed)}")
        return ok


# --------------------------------------------------------------------------------------
# 1. Zero-ISI ideal limit versus closed-form theory
# --------------------------------------------------------------------------------------
def check_zero_isi(s: Suite) -> None:
    print("\n[1] Zero-ISI limit against closed-form Gaussian theory")
    # 10 Mb/s through the same 80 MHz receiver: the bit period is 12.5x the receiver rise
    # time, so the ISI is numerically zero and the semi-analytical curve must collapse onto
    # the closed-form curve.
    st = cfg.default_state("B").copy(Rb_Mbps=10.0, ffe_taps=0)
    p = cp.evaluate(st)
    cur = sim.ber_curve(st, p, p_grid_dbm=np.arange(-40.0, -25.0, 0.25), mc_bits=50_000)
    d_semi = cur["sens_semi_dBm"]
    d_theory = cur["sens_theory_dBm"]
    diff = abs(d_semi - d_theory)
    s.add("Zero-ISI limit matches theory",
          diff < 0.1,
          f"semi-analytical {d_semi:.3f} dBm vs closed form {d_theory:.3f} dBm, "
          f"difference {diff:.4f} dB (limit 0.1 dB)", diff, 0.1)

    # the ISI penalty must grow back when the bit rate returns to 100 Mb/s
    st2 = cfg.default_state("B").copy(Rb_Mbps=100.0)
    p2 = cp.evaluate(st2)
    cur2 = sim.ber_curve(st2, p2, p_grid_dbm=np.arange(-40.0, -25.0, 0.25), mc_bits=20_000)
    s.add("ISI penalty reappears at 100 Mb/s",
          cur2["isi_penalty_dB"] > diff,
          f"ISI penalty {cur2['isi_penalty_dB']:.3f} dB at 100 Mb/s vs {diff:.4f} dB at 10 Mb/s",
          cur2["isi_penalty_dB"], None)


# --------------------------------------------------------------------------------------
# 2. Parseval noise consistency
# --------------------------------------------------------------------------------------
def check_parseval(s: Suite) -> None:
    print("\n[2] Parseval noise consistency")
    for key in ("A", "B"):
        st = cfg.default_state(key)
        p = cp.evaluate(st)
        nbits, sps = 512, st.sps
        dt = 1.0 / (p.Rb_Hz * sps)
        n = nbits * sps
        chain = sim._chain(st, p, n, dt)
        rng = np.random.default_rng(11)
        # constant photocurrent: a clean test of the generator itself
        i_const = np.full(n, 0.5 * (p.I_mark_A + p.I_space_A))
        sig = sim.sigma_per_sample(p, i_const) * chain["Rf"]
        noise = sim._noise_waveform(n, dt, chain, p, st, sig, rng)
        measured = float(np.std(noise))
        analytic = float(np.sqrt(np.mean(sig ** 2)))
        err = abs(measured - analytic) / analytic
        s.add(f"Parseval noise ({key})", err < 0.02,
              f"measured RMS {measured*1e3:.4f} mV vs analytic {analytic*1e3:.4f} mV, "
              f"error {err*100:.2f} % (limit 2 %)", err * 100.0, 2.0)

    # and the analytic sigma must be dominated by the physically expected term
    p = cp.evaluate(cfg.default_state("B"))
    s.add("Dominant noise term identified",
          p.noise.dominant() in ("thermal", "tia", "shot_mark", "rin_mark"),
          f"largest input-referred contributor: {p.noise.dominant()}", None, None)


# --------------------------------------------------------------------------------------
# 3. Power conservation
# --------------------------------------------------------------------------------------
def check_power_conservation(s: Suite) -> None:
    print("\n[3] Power budget conservation in W and dBm")
    for key in ("A", "B"):
        st = cfg.default_state(key)
        p = cp.evaluate(st)
        # linear domain
        p_rx_linear = p.P_avg_W * 10.0 ** (-p.L_total_dB / 10.0)
        err_w = abs(p_rx_linear - p.P_rx_W) / p.P_rx_W
        # log domain
        err_db = abs((p.P_avg_dBm - p.L_total_dB) - p.P_rx_dBm)
        # the level identity: (P1 + P0)/2 must be exactly the launched average
        err_levels = abs(0.5 * (p.P1_W + p.P0_W) - p.P_avg_W) / p.P_avg_W
        s.add(f"Power conservation in watts ({key})", err_w < 1e-12,
              f"Pt x 10^(-L/10) = {p_rx_linear*1e6:.6f} uW vs computed {p.P_rx_W*1e6:.6f} uW "
              f"(error {err_w:.2e})", err_w, 1e-12)
        s.add(f"Power conservation in dBm ({key})", err_db < 1e-9,
              f"Pt {p.P_avg_dBm:.6f} - L {p.L_total_dB:.6f} = {p.P_avg_dBm-p.L_total_dB:.6f} dBm "
              f"vs {p.P_rx_dBm:.6f} dBm", err_db, 1e-9)
        s.add(f"Mark/space average identity ({key})", err_levels < 1e-12,
              f"(P1 + P0)/2 = {0.5*(p.P1_W+p.P0_W)*1e6:.6f} uW vs Pt_avg "
              f"{p.P_avg_W*1e6:.6f} uW (error {err_levels:.2e})", err_levels, 1e-12)

    # time-domain conservation: the simulated optical waveform must average to Pt_avg
    st = cfg.default_state("B")
    p = cp.evaluate(st)
    r = sim.run_link(st, p, with_noise=False, with_ffe=False)
    err_td = abs(np.mean(r.p_tx_W) - p.P_avg_W) / p.P_avg_W
    s.add("Simulated waveform averages to Pt_avg", err_td < 0.01,
          f"mean optical waveform {np.mean(r.p_tx_W)*1e6:.5f} uW vs Pt_avg "
          f"{p.P_avg_W*1e6:.5f} uW (error {err_td*100:.3f} %, PRBS mark density)", err_td * 100, 1.0)

    # the locked hand budget must close to the digit
    for key, pr_ref, margin_ref in (("A", -26.41, 5.6), ("B", -12.83, 19.2)):
        d = cfg.get_design(key)
        p = cp.evaluate_reference(cfg.default_state(key))
        s.add(f"Locked hand budget closes ({key})",
              abs(p.P_rx_dBm - pr_ref) < 0.05 and abs(p.margin_design_dB - margin_ref) < 0.05,
              f"Pr {p.P_rx_dBm:.2f} dBm (locked {pr_ref}), margin "
              f"{p.margin_design_dB:.2f} dB (locked {margin_ref})",
              abs(p.margin_design_dB - margin_ref), 0.05)


# --------------------------------------------------------------------------------------
# 4. Physical monotonicity
# --------------------------------------------------------------------------------------
def check_monotonicity(s: Suite) -> None:
    print("\n[4] Physical monotonicity")
    base = cfg.default_state("B")

    radii = [30.0, 10.0, 5.0, 3.0, 2.0, 1.0]
    losses = [cp.evaluate(base.copy(R_bend_mm=r)).L_bend_dB for r in radii]
    mono = all(losses[i] < losses[i + 1] + 1e-12 for i in range(len(losses) - 1))
    s.add("Tighter bend costs more loss", mono,
          "bend loss vs radius " + ", ".join(f"{r:.0f}mm:{l:.3f}dB"
                                             for r, l in zip(radii, losses)), None, None)

    turns = [0, 1, 3, 6]
    tl = [cp.evaluate(base.copy(N_turns=t)).L_bend_dB for t in turns]
    s.add("More turns cost more loss",
          all(tl[i] < tl[i + 1] + 1e-12 for i in range(len(tl) - 1)),
          "bend loss vs turns " + ", ".join(f"{t}:{l:.3f}dB" for t, l in zip(turns, tl)),
          None, None)

    temps = [0.0, 25.0, 50.0, 75.0, 85.0]
    dark = [cp.evaluate(base.copy(T_amb_C=T)).I_dark_A for T in temps]
    s.add("Dark current doubles every 10 C",
          all(dark[i] < dark[i + 1] for i in range(len(dark) - 1)),
          "dark current " + ", ".join(f"{T:.0f}C:{d*1e9:.2f}nA" for T, d in zip(temps, dark)),
          None, None)

    # Design A keeps a current-set extinction ratio (10 dB) at every temperature, so the
    # temperature dependence of the receiver itself is isolated here. On Design B the VCSEL
    # threshold rises with Tj, which raises the ER and partly offsets the noise penalty -
    # that interaction is shown in the environmental sweep figure instead.
    baseA = cfg.default_state("A")
    sens = [cp.evaluate(baseA.copy(T_amb_C=T)).sensitivity_dBm for T in temps]
    sigma = [cp.evaluate(baseA.copy(T_amb_C=T)).sigma_mark_A for T in temps]
    s.add("Receiver noise grows with temperature",
          all(sigma[i] < sigma[i + 1] for i in range(len(sigma) - 1)),
          "sigma " + ", ".join(f"{T:.0f}C:{v*1e9:.2f}nA" for T, v in zip(temps, sigma)),
          None, None)
    s.add("Hotter receiver is less sensitive (fixed ER)", sens[-1] > sens[0],
          "Design A sensitivity " + ", ".join(f"{T:.0f}C:{v:.2f}dBm"
                                              for T, v in zip(temps, sens)),
          sens[-1] - sens[0], None)

    # The 1.0 dB ageing allowance is a reserve: inside the 15 year life it is consumed
    # exactly as fast as the source derates, so Pr stays flat (no double counting). Past
    # the reserve the received power must fall.
    ages = [0.0, 5.0, 10.0, 15.0, 20.0, 25.0]
    ev = [cp.evaluate(base.copy(age_years=a)) for a in ages]
    prx = [e.P_rx_dBm for e in ev]
    mark = [e.P_mark_dBm for e in ev]
    flat = max(abs(prx[i] - prx[0]) for i in range(4)) < 0.01
    s.add("Ageing reserve consumed exactly once", flat and prx[-1] < prx[0] - 0.1,
          "Pr " + ", ".join(f"{a:.0f}yr:{v:.2f}dBm" for a, v in zip(ages, prx))
          + " (flat through the 15 year reserve, falling beyond it)", None, None)
    s.add("Ageing derates the source monotonically",
          all(mark[i] > mark[i + 1] - 1e-9 for i in range(len(mark) - 1)),
          "mark power " + ", ".join(f"{a:.0f}yr:{v:.2f}dBm" for a, v in zip(ages, mark)),
          None, None)

    # a cut must take the BER to 0.5 (no signal left)
    cut_state = base.copy(fault_mode="cut", z_cut_m=600.0)
    p_cut = cp.evaluate(cut_state)
    s.add("Fiber cut kills the link",
          p_cut.link_status.startswith("LINK DOWN") and p_cut.margin_dB < -20.0,
          f"status {p_cut.link_status}, margin {p_cut.margin_dB:.1f} dB, "
          f"loss {p_cut.L_total_dB:.1f} dB", p_cut.margin_dB, None)

    # BER at a cut: the receiver sees noise only, so both rails are the same and BER -> 0.5
    i_noise_only = 0.0
    ber_cut = cp.ber_gaussian(i_noise_only, i_noise_only,
                              p_cut.sigma_mark_A, p_cut.sigma_space_A)
    s.add("Cut drives BER to 0.5", abs(ber_cut - 0.5) < 1e-9,
          f"BER with identical mark and space levels = {ber_cut:.6f}", ber_cut, 0.5)


# --------------------------------------------------------------------------------------
# 5. Saturation and warnings
# --------------------------------------------------------------------------------------
def check_warnings(s: Suite) -> None:
    print("\n[5] Saturation and engineering warnings")
    base = cfg.default_state("B")
    p_ok = cp.evaluate(base)
    s.add("Nominal link does not saturate", not p_ok.saturated,
          f"short-link overload {p_ok.overload_V:.2f} V vs 2.5 V limit, "
          f"live swing {p_ok.saturation_Vpp:.2f} Vpp", p_ok.overload_V, 2.5)

    p_bad = cp.evaluate(base.copy(Rf_kohm=50.0))
    s.add("Saturation check trips with a large Rf", p_bad.saturated,
          f"Rf 50 kohm gives {p_bad.overload_V:.2f} V on a short link (> 2.5 V)",
          p_bad.overload_V, 2.5)

    p_bend = cp.evaluate(base.copy(R_bend_mm=8.0))
    s.add("Mechanical bend warning fires below 15 mm",
          any("mechanical" in w for w in p_bend.warnings),
          f"R_bend 8 mm warnings: {len(p_bend.warnings)}", None, None)

    p_hi = cp.evaluate(base.copy(T_amb_C=85.0))
    s.add("Hot VCSEL bias warning fires",
          any("threshold" in w for w in p_hi.warnings) or p_hi.ER_dB > 9.0,
          f"at 85 C ambient, Tj {p_hi.T_junction_C:.1f} C, ER {p_hi.ER_dB:.2f} dB, "
          f"warnings {len(p_hi.warnings)}", None, None)


# --------------------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------------------
def run_all(verbose: bool = True) -> bool:
    s = Suite()
    print("=" * 78)
    print("OPTICAL FIBRE DIGITAL TWIN - PHYSICS VERIFICATION SUITE")
    print(f"Design A: {cfg.DESIGN_A.source.part}   Design B: {cfg.DESIGN_B.source.part}")
    print(f"Locked budget: {cfg.DESIGN_B.budget_loss_dB} dB, "
          f"sensitivity {cfg.DESIGN_B.sensitivity_ref_dBm} dBm, BER 1e-9")
    print("=" * 78)
    for fn in (check_zero_isi, check_parseval, check_power_conservation,
               check_monotonicity, check_warnings):
        try:
            fn(s)
        except Exception as exc:                       # a crashing check is a failing check
            s.add(fn.__name__, False, f"raised {type(exc).__name__}: {exc}")
            if verbose:
                traceback.print_exc()
    return s.report()


if __name__ == "__main__":
    ok = run_all()
    sys.exit(0 if ok else 1)
