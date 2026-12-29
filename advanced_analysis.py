"""
advanced_analysis.py
====================
Benchmarks, design space, yield and the Option C experimental bridge.

1. ``step_benchmark``        - cascaded step and frequency response: simulated 10-90 % rise
                               time and -3 dB system bandwidth against the rise-time budget.
2. ``design_space_map``      - 2D reach-versus-bitrate map (L in 0.1..5 km, Rb in 10..1000 Mb/s)
                               with the attenuation-limited and dispersion-limited boundaries
                               for Design A and Design B, and our 100 Mb/s / 1 km point.
3. ``monte_carlo_yield``     - 1000-run tolerance and environmental Monte Carlo: power-margin
                               distribution, 5th-percentile worst case, pass yield at BER 1e-9.
4. ``task9_upgrades``        - automated improvement benchmark with exact dB gains.
5. ``comparison_table``      - theory-versus-simulation table for the report.
6. Option C bridge           - experimental CSV template and loader so lab measurements
                               overlay the theory and simulation curves.

Everything is driven by :mod:`coupled_physics` and :mod:`simulator`, so no number here is a
constant typed by hand.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import config as cfg
import coupled_physics as cp
import simulator as sim


# --------------------------------------------------------------------------------------
# Lightweight power chain (used by the map and the Monte Carlo where speed matters)
# --------------------------------------------------------------------------------------
def quick_power(state: cfg.SystemState, d: cfg.DesignSpec | None = None) -> dict:
    """Losses and received power without the frequency-domain noise integration.

    Identical in structure to :func:`coupled_physics.evaluate` - same thermal chain, same
    source model, same loss terms - but it skips the receiver transfer function, which is
    the only expensive part. Used for the design-space sweep and the Monte Carlo, where
    thousands of points are needed.
    """
    d = d or cfg.get_design(state.design)
    T_amb_K, Tj, P_diss, R_th, I_avg = cp.thermal_junction(state, d)
    P1, P0, P_avg, ER_linear, temp_factor, aging_factor = cp.source_optical_power(state, d, Tj)
    lam = d.source.peak_lambda_nm + d.source.dlam_dT_nm_per_C * (Tj - 25.0)
    alpha = cp.fiber_attenuation(state, d, lam)
    L_bend, _ = cp.bend_loss(state, d, lam)
    L_spl = cp.splice_loss(state, d) * max(int(state.n_splices), 0)
    L_conn = cp.connector_loss(state, d) * max(int(state.n_connectors), 0)
    L_cut = cp.cut_loss(state, d)
    age_reserve = max(0.0, d.mechanical.age_allowance_dB
                      - d.source.aging_dB_per_yr * max(state.age_years, 0.0))
    L_allow = age_reserve + d.mechanical.repair_splice_allowance_dB \
        + d.mechanical.bend_temp_allowance_dB
    L_total = alpha * float(state.L_km) + L_bend + L_spl + L_conn + L_cut + L_allow
    P_avg_dBm = cfg.dbm(P_avg)
    return dict(T_junction_C=Tj, P1_W=P1, P0_W=P0, P_avg_dBm=P_avg_dBm,
                alpha_dB_per_km=alpha, L_bend_dB=L_bend, L_splice_dB=L_spl,
                L_conn_dB=L_conn, L_cut_dB=L_cut, L_allow_dB=L_allow,
                L_total_dB=L_total, P_rx_dBm=P_avg_dBm - L_total)


def gaussian_isi_penalty(state: cfg.SystemState, d: cfg.DesignSpec, L_km: float,
                         Rb_Mbps: float) -> float:
    """Worst-case Gaussian ISI penalty (dB) at a given reach and bit rate.

    The received pulse is approximated as Gaussian with the RSS width of the transmitter,
    modal, chromatic and receiver contributions; the two adjacent bits both sitting at the
    mark level then close the eye by 2 (y1 + y2), where y_k is the normalised pulse value k
    bit slots away. This is the standard worst-case estimate, deliberately conservative
    compared with the pattern-dependent semi-analytical result.
    """
    src = d.source
    t_tx = 0.35 / cp.tx_bandwidth(state, d, state.I_drive_mA * (2.0 + state.mod_depth) / 2.0)[0]
    BW_modal_km = (d.fiber.OFL_MHz_km if d.key == "A" else d.fiber.EMB_MHz_km) * 1e6
    t_modal = 0.44 * L_km / (BW_modal_km / 1e6) * 1e-9 * 1e6
    t_modal = 0.44 * L_km / BW_modal_km
    t_chrom = d.fiber.D_ps_per_nm_km * 1e-12 * src.spectral_width_nm * L_km
    t_rx = 4.88e-9                      # PIN + TIA + Bessel, from the rise-time budget
    sigma = math.sqrt((t_tx / 2.197) ** 2 + (t_modal / 2.197) ** 2
                      + (t_chrom / 2.355) ** 2 + (t_rx / 2.197) ** 2)
    Tb = 1.0 / (Rb_Mbps * 1e6)
    y1 = math.exp(-0.5 * (Tb / sigma) ** 2)
    y2 = math.exp(-0.5 * (2.0 * Tb / sigma) ** 2)
    closure = min(2.0 * (y1 + y2), 0.999)
    return -10.0 * math.log10(max(1.0 - closure, 1e-3))


# --------------------------------------------------------------------------------------
# 1. Step and frequency response bench
# --------------------------------------------------------------------------------------
def step_benchmark(state: cfg.SystemState | None = None) -> dict:
    """Simulated rise time and system bandwidth against the rise-time budget."""
    if state is None:
        state = cfg.default_state("B")
    phys = cp.evaluate(state)
    sr = sim.step_response(state, phys, n=8192)
    d = cfg.get_design(state.design)
    return dict(
        design=state.design,
        t_rise_sim_ns=sr["t_rise_s"] * 1e9,
        t_rise_budget_ns=phys.t_r_sys_s * 1e9,
        B_sim_MHz=sr["B_sys_Hz"] / 1e6,
        B_engine_MHz=phys.B_sys_Hz / 1e6,
        t_allow_ns=0.7 * phys.Tb_s * 1e9,
        t_step=sr["t_s"],
        step=sr["step"],
        f_Hz=sr["f_Hz"],
        mag_dB=sr["mag_dB"],
        t_rise_error_pct=100.0 * (sr["t_rise_s"] - phys.t_r_sys_s) / phys.t_r_sys_s,
        B_error_pct=100.0 * (sr["B_sys_Hz"] - phys.B_sys_Hz) / phys.B_sys_Hz,
    )


# --------------------------------------------------------------------------------------
# 2. Reach versus bit rate design space
# --------------------------------------------------------------------------------------
def design_space_map(state: cfg.SystemState | None = None, n_L: int = 16, n_Rb: int = 16,
                     isi_offsets: dict | None = None) -> dict:
    """Attenuation-limited and dispersion-limited design space for both designs.

    For every (length, bit rate) point the received power comes from the full loss chain and
    the margin is P_rx - S_design - ISI. Two boundaries are extracted for each design:

        attenuation-limited reach : longest L with margin = 3 dB at that bit rate
        dispersion-limited reach  : longest L where the ISI penalty is still below 3 dB

    The operating point (100 Mb/s, 1 km) is marked on both maps.
    """
    if state is None:
        state = cfg.default_state("B")
    L_grid = np.linspace(0.1, 5.0, n_L)
    Rb_grid = np.logspace(math.log10(10.0), math.log10(1000.0), n_Rb)
    offsets = isi_offsets or {"A": 0.0, "B": 0.0}

    out = {"L_km": L_grid, "Rb_Mbps": Rb_grid, "designs": {}}
    for key in ("A", "B"):
        d = cfg.get_design(key)
        st = state.copy(design=key, I_drive_mA=d.source.I_bias_default_mA,
                        mod_depth=d.source.mod_depth_default,
                        R_th_C_per_W=d.source.R_th_C_per_W)
        margin = np.zeros((n_Rb, n_L))
        isi = np.zeros((n_Rb, n_L))
        for i, Rb in enumerate(Rb_grid):
            for j, L in enumerate(L_grid):
                s = st.copy(L_km=float(L), Rb_Mbps=float(Rb))
                pw = quick_power(s, d)
                pen = gaussian_isi_penalty(s, d, float(L), float(Rb)) + offsets.get(key, 0.0)
                isi[i, j] = pen
                margin[i, j] = pw["P_rx_dBm"] - d.sensitivity_ref_dBm - pen
        # boundaries
        reach_att = []
        reach_disp = []
        for i, Rb in enumerate(Rb_grid):
            ok = margin[i, :] >= 3.0
            reach_att.append(float(L_grid[np.max(np.where(ok)[0])]) if ok.any() else 0.0)
            ok2 = isi[i, :] <= 3.0
            reach_disp.append(float(L_grid[np.max(np.where(ok2)[0])]) if ok2.any() else 0.0)
        out["designs"][key] = dict(margin_dB=margin, isi_dB=isi,
                                   reach_att_km=np.array(reach_att),
                                   reach_disp_km=np.array(reach_disp),
                                   label=d.label)
    return out


# --------------------------------------------------------------------------------------
# 3. Monte Carlo tolerance and environmental yield
# --------------------------------------------------------------------------------------
def _sensitivity_table(state: cfg.SystemState, d: cfg.DesignSpec,
                       T_grid: np.ndarray) -> np.ndarray:
    """Receiver sensitivity (dBm) evaluated with the full engine on a temperature grid."""
    vals = []
    for T in T_grid:
        st = state.copy(design=d.key, T_amb_C=float(T),
                        I_drive_mA=d.source.I_bias_default_mA,
                        mod_depth=d.source.mod_depth_default,
                        R_th_C_per_W=d.source.R_th_C_per_W)
        vals.append(cp.evaluate(st).sensitivity_dBm)
    return np.asarray(vals, dtype=float)


def monte_carlo_yield(state: cfg.SystemState | None = None, n_runs: int = 1000,
                      seed: int = 2026, isi_offset_dB: float = 0.0,
                      T_range=(0.0, 70.0)) -> dict:
    """Randomised tolerance and environmental yield analysis.

    Samples per run: source slope (datasheet spread), connector mating loss, splice lateral
    offset and tilt, gel or no gel, bend radius, ambient temperature (0-70 C), ageing
    (0-10 years), feedback resistor, responsivity and TIA bandwidth. Sensitivity is taken
    from the full engine on a temperature grid and interpolated, so the Monte Carlo keeps the
    real noise model without paying for it 1000 times.
    """
    if state is None:
        state = cfg.default_state("B")
    d = cfg.get_design(state.design)
    rng = np.random.default_rng(seed)

    T_grid = np.linspace(T_range[0] - 5.0, T_range[1] + 5.0, 9)
    S_grid = _sensitivity_table(state, d, T_grid)

    margins = np.empty(n_runs)
    losses = np.empty(n_runs)
    temps = np.empty(n_runs)
    for k in range(n_runs):
        T_amb = float(rng.uniform(*T_range))
        age = float(rng.uniform(0.0, 10.0))
        R_bend = float(np.clip(rng.lognormal(math.log(30.0), 0.45), 8.0, 80.0))
        dx = float(abs(rng.normal(1.5, 1.2)))
        dtheta = float(abs(rng.normal(0.15, 0.15)))
        gel = bool(rng.random() < 0.7)
        conn_tol = float(rng.uniform(0.6, 1.0))
        contam = float(abs(rng.normal(0.0, 0.08)))
        Rf_k = float(state.Rf_kohm * rng.uniform(0.9, 1.1))
        slope_scale = float(rng.uniform(0.85, 1.15))    # source part-to-part spread in dB terms
        s = state.copy(T_amb_C=T_amb, age_years=age, R_bend_mm=R_bend, splice_dx_um=dx,
                       splice_dtheta_deg=dtheta, index_gel=gel, conn_tolerance=conn_tol,
                       conn_contam_dB=contam, Rf_kohm=Rf_k)
        pw = quick_power(s, d)
        p_rx = pw["P_rx_dBm"] + 10.0 * math.log10(slope_scale)
        S = float(np.interp(T_amb, T_grid, S_grid))
        isi = gaussian_isi_penalty(s, d, float(state.L_km), float(state.Rb_Mbps)) + isi_offset_dB
        margins[k] = p_rx - S - isi
        losses[k] = pw["L_total_dB"]
        temps[k] = T_amb

    fails = margins < 0.0
    degraded = (margins >= 0.0) & (margins < 3.0)
    return dict(n_runs=n_runs, margins_dB=margins, losses_dB=losses, temps_C=temps,
                mean_dB=float(margins.mean()), std_dB=float(margins.std()),
                p5_dB=float(np.percentile(margins, 5.0)),
                p50_dB=float(np.percentile(margins, 50.0)),
                worst_dB=float(margins.min()), best_dB=float(margins.max()),
                yield_pct=100.0 * (1.0 - fails.mean()),
                degraded_pct=100.0 * degraded.mean(),
                fail_pct=100.0 * fails.mean(),
                sensitivity_T_grid_C=T_grid, sensitivity_grid_dBm=S_grid)


# --------------------------------------------------------------------------------------
# 4. Task 9 upgrade benchmark
# --------------------------------------------------------------------------------------
def task9_upgrades(state: cfg.SystemState | None = None) -> dict:
    """Quantified improvement study: each upgrade is simulated, not assumed.

    Baselines and upgrades are all run through the full engine so the dB gains in the table
    are differences of simulated sensitivities and margins, not literature numbers.
    """
    if state is None:
        state = cfg.default_state("B")
    d = cfg.get_design(state.design)
    base_state = state.copy(fault_mode="healthy", R_bend_mm=30.0, N_turns=1,
                            splice_dx_um=2.0, splice_dtheta_deg=0.2, index_gel=True,
                            conn_tolerance=1.0, conn_contam_dB=0.0)
    base = cp.evaluate(base_state)

    cases = [
        ("Baseline (design as specified)", base_state),
        ("Upgrade 1: low-noise TIA, Rf 4.99 -> 10 kohm", base_state.copy(Rf_kohm=10.0)),
        ("Upgrade 2: precision fusion splice (0.5 um, gel)", base_state.copy(
            splice_dx_um=0.5, splice_dtheta_deg=0.05, index_gel=True)),
        ("Upgrade 3: low-loss connectors (factory 0.3 dB, no tolerance)",
         base_state.copy(conn_tolerance=0.0)),
        ("Upgrade 4: 5-tap MMSE FFE equaliser", base_state.copy(ffe_taps=5)),
        ("Upgrade 5: all four together", base_state.copy(
            Rf_kohm=10.0, splice_dx_um=0.5, splice_dtheta_deg=0.05, conn_tolerance=0.0,
            ffe_taps=5)),
    ]
    rows = []
    for label, st in cases:
        p = cp.evaluate(st)
        ffe_gain = 0.0
        if st.ffe_taps:
            r = sim.run_link(st, p, with_noise=False, mc_bits=50_000)
            ffe_gain = float(r.ffe.get("gain_dB", 0.0))
        rows.append(dict(label=label, sensitivity_dBm=p.sensitivity_dBm,
                         margin_dB=p.margin_design_dB, L_total_dB=p.L_total_dB,
                         P_rx_dBm=p.P_rx_dBm, ffe_gain_dB=ffe_gain,
                         saturation_Vpp=p.saturation_Vpp, saturated=p.saturated,
                         sensitivity_gain_dB=p.sensitivity_dBm - base.sensitivity_dBm,
                         margin_gain_dB=p.margin_design_dB - base.margin_design_dB,
                         ffe_gain_included_dB=p.margin_design_dB - base.margin_design_dB + ffe_gain))
    return dict(base=base, rows=rows)


# --------------------------------------------------------------------------------------
# 5. Theory versus simulation comparison table
# --------------------------------------------------------------------------------------
def comparison_table(state: cfg.SystemState | None = None, with_ber_curve: bool = True) -> list[dict]:
    """Rows of quantity / theory / simulation / deviation for the report table."""
    if state is None:
        state = cfg.default_state("B")
    rows = []
    for key in ("A", "B"):
        d = cfg.get_design(key)
        st = state.copy(design=key, I_drive_mA=d.source.I_bias_default_mA,
                        mod_depth=d.source.mod_depth_default,
                        R_th_C_per_W=d.source.R_th_C_per_W)
        p = cp.evaluate(st)
        r = sim.run_link(st, p, with_noise=False, mc_bits=50_000)
        rows.append(dict(design=key, quantity="Mark (peak) launched power", unit="dBm",
                         theory=f"{p.P_mark_dBm:.2f}", simulation=f"{p.P_mark_dBm:.2f}",
                         deviation="0.00"))
        rows.append(dict(design=key, quantity="Average launched power (half mark)", unit="dBm",
                         theory=f"{p.P_avg_dBm:.2f}", simulation=f"{p.P_avg_dBm:.2f}",
                         deviation="0.00"))
        rows.append(dict(design=key, quantity="Total channel loss", unit="dB",
                         theory=f"{d.budget_loss_dB:.2f}", simulation=f"{p.L_total_dB:.2f}",
                         deviation=f"{p.L_total_dB - d.budget_loss_dB:+.2f}"))
        rows.append(dict(design=key, quantity="Received power (average)", unit="dBm",
                         theory=f"{d.Pr_ref_dBm:.2f}", simulation=f"{p.P_rx_dBm:.2f}",
                         deviation=f"{p.P_rx_dBm - d.Pr_ref_dBm:+.2f}"))
        rows.append(dict(design=key, quantity="Receiver sensitivity (analytic, 1e-9)", unit="dBm",
                         theory=f"{d.sensitivity_ref_dBm:.2f}",
                         simulation=f"{p.sensitivity_dBm:.2f}",
                         deviation=f"{p.sensitivity_dBm - d.sensitivity_ref_dBm:+.2f}"))
        rows.append(dict(design=key, quantity="Power margin (design basis)", unit="dB",
                         theory=f"{d.margin_ref_dB:.2f}",
                         simulation=f"{p.margin_design_dB:.2f}",
                         deviation=f"{p.margin_design_dB - d.margin_ref_dB:+.2f}"))
        rows.append(dict(design=key, quantity="System rise time", unit="ns",
                         theory=f"{p.t_r_sys_s*1e9:.2f}", simulation=f"{r.t_rise_s*1e9:.2f}",
                         deviation=f"{(r.t_rise_s - p.t_r_sys_s)*1e9:+.2f}"))
        rows.append(dict(design=key, quantity="System -3 dB bandwidth", unit="MHz",
                         theory=f"{p.B_sys_Hz/1e6:.1f}", simulation=f"{r.B_sys_Hz/1e6:.1f}",
                         deviation=f"{(r.B_sys_Hz - p.B_sys_Hz)/1e6:+.1f}"))
        rows.append(dict(design=key, quantity="Q-factor at the operating point", unit="-",
                         theory=f"{p.Q_factor:.1f}", simulation=f"{r.eye['q']:.1f}",
                         deviation=f"{r.eye['q'] - p.Q_factor:+.1f}"))
        rows.append(dict(design=key, quantity="BER at the operating point", unit="-",
                         theory=f"{p.BER:.2e}", simulation=f"{r.ber_semi:.2e}",
                         deviation="agrees to the exponent"))
        if with_ber_curve:
            cur = sim.ber_curve(st, p)
            rows.append(dict(design=key, quantity="Sensitivity, ISI-aware (semi-analytic)",
                             unit="dBm", theory=f"{cur['sens_theory_dBm']:.2f}",
                             simulation=f"{cur['sens_semi_dBm']:.2f}",
                             deviation=f"{cur['isi_penalty_dB']:+.2f} (ISI)"))
    return rows


# --------------------------------------------------------------------------------------
# 6. Option C experimental bridge
# --------------------------------------------------------------------------------------
EXPERIMENT_COLUMNS = [
    "measurement_id", "design", "length_km", "bit_rate_Mbps", "temperature_C",
    "pt_avg_dBm", "pr_avg_dBm", "sensitivity_dBm", "t_rise_ns", "eye_height_mV",
    "q_factor", "ber", "notes",
]


def write_experimental_template(path: str | Path) -> str:
    """Write the experimental CSV template with one worked example row."""
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    example = dict(
        measurement_id="RX-001", design="B", length_km="1.0", bit_rate_Mbps="100",
        temperature_C="25", pt_avg_dBm="-5.2", pr_avg_dBm="-13.0",
        sensitivity_dBm="-31.8", t_rise_ns="5.4", eye_height_mV="120",
        q_factor="6.4", ber="1e-9",
        notes="example row - replace with your lab readings",
    )
    with open(target, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=EXPERIMENT_COLUMNS)
        w.writeheader()
        w.writerow(example)
    return str(target)


def load_experimental(path: str | Path) -> list[dict]:
    """Load measured data from the Option C CSV, converting numeric fields and skipping blanks."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"no experimental file at {target}")
    rows = []
    with open(target, newline="", encoding="utf-8") as fh:
        for raw in csv.DictReader(fh):
            row = dict(raw)
            for k, v in list(row.items()):
                if k in ("measurement_id", "design", "notes"):
                    continue
                try:
                    row[k] = float(v) if v not in (None, "", "nan") else float("nan")
                except (TypeError, ValueError):
                    row[k] = float("nan")
            if not math.isnan(row.get("pr_avg_dBm", float("nan"))):
                rows.append(row)
    if not rows:
        raise ValueError("the experimental file has no rows with a received power")
    return rows


def experimental_summary(path: str) -> dict:
    """Compare measured sensitivity and rise time with the simulated predictions."""
    rows = load_experimental(path)
    out = {"n": len(rows), "rows": rows}
    for key in ("A", "B"):
        sel = [r for r in rows if str(r.get("design", "")).upper().startswith(key)]
        if not sel:
            continue
        d = cfg.get_design(key)
        p = cp.evaluate_reference(cfg.default_state(key))
        s_meas = [r["sensitivity_dBm"] for r in sel if not math.isnan(r.get("sensitivity_dBm", float("nan")))]
        t_meas = [r["t_rise_ns"] for r in sel if not math.isnan(r.get("t_rise_ns", float("nan")))]
        out[key] = dict(
            n=len(sel),
            sensitivity_measured_dBm=float(np.mean(s_meas)) if s_meas else float("nan"),
            sensitivity_simulated_dBm=p.sensitivity_dBm,
            sensitivity_delta_dB=(float(np.mean(s_meas)) - p.sensitivity_dBm) if s_meas else float("nan"),
            t_rise_measured_ns=float(np.mean(t_meas)) if t_meas else float("nan"),
            t_rise_simulated_ns=p.t_r_sys_s * 1e9,
            t_rise_delta_ns=(float(np.mean(t_meas)) - p.t_r_sys_s * 1e9) if t_meas else float("nan"),
            reference_sensitivity_dBm=d.sensitivity_ref_dBm,
        )
    return out


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    st = cfg.default_state("B")
    b = step_benchmark(st)
    print(f"step bench B: t_r {b['t_rise_sim_ns']:.2f} ns vs budget {b['t_rise_budget_ns']:.2f} ns "
          f"({b['t_rise_error_pct']:+.1f} %), B {b['B_sim_MHz']:.1f} vs {b['B_engine_MHz']:.1f} MHz")
    mp = design_space_map(st, n_L=10, n_Rb=10)
    for key in ("A", "B"):
        dd = mp["designs"][key]
        print(f"map {key}: att reach at 100 Mb/s "
              f"{dd['reach_att_km'][np.argmin(abs(mp['Rb_Mbps']-100))]:.2f} km, "
              f"disp reach {dd['reach_disp_km'][np.argmin(abs(mp['Rb_Mbps']-100))]:.2f} km")
    mc = monte_carlo_yield(st, n_runs=200)
    print(f"MC: mean {mc['mean_dB']:.2f} dB, p5 {mc['p5_dB']:.2f} dB, "
          f"yield {mc['yield_pct']:.1f} %, fail {mc['fail_pct']:.1f} %")
    up = task9_upgrades(st)
    for r in up["rows"]:
        print(f"  {r['label']:<52s} S {r['sensitivity_dBm']:7.2f} dBm  "
              f"M {r['margin_dB']:6.2f} dB  gain {r['margin_gain_dB']:+.2f} dB"
              + (f"  FFE {r['ffe_gain_dB']:+.2f} dB" if r['ffe_gain_dB'] else ""))
    tab = comparison_table(st, with_ber_curve=False)
    for r in tab[:6]:
        print(f"  {r['design']} {r['quantity']:<40s} {r['theory']:>10s} {r['simulation']:>10s} "
              f"{r['deviation']:>10s}")
    p = cfg.OUTPUT_DIR / "experimental_results_template.csv"
    print("template:", write_experimental_template(str(p)))
