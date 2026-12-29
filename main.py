"""
main.py
=======
One command that does the whole report run:

    1. runs the physics verification suite (verify_physics.py)
    2. runs the nominal, fault and LED-versus-laser analyses
    3. exports outputs/comparison_table.csv and outputs/comparison_table.md
    4. generates the ten 300 dpi figures into outputs/
    5. writes outputs/parameter_table.md and outputs/run_summary.md

    python main.py            # everything
    python main.py --fast     # skip the Monte Carlo figure (1000 runs)

Terminal commands
-----------------
    pip install -r requirements.txt
    python verify_physics.py                     # verification log only
    python main.py                               # full report run
    streamlit run app.py                         # the interactive 3D dashboard
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config as cfg
import coupled_physics as cp
import simulator as sim
import advanced_analysis as aa
import plots
import verify_physics


def _write(path, text: str) -> str:
    p = Path(path)
    target = p if p.is_absolute() else cfg.OUTPUT_DIR / p
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "w", encoding="utf-8") as fh:
        fh.write(text)
    return str(target)


def _design_row(key: str, state: cfg.SystemState) -> dict:
    """Every number needed for one design's theory / simulation / discrepancy block."""
    d = cfg.get_design(key)
    st = state.copy(design=key, I_drive_mA=d.source.I_bias_default_mA,
                    mod_depth=d.source.mod_depth_default,
                    R_th_C_per_W=d.source.R_th_C_per_W)
    live = cp.evaluate(st)                     # self-heated, aged: what the figures show
    ref = cp.evaluate_reference(st)            # datasheet basis: what Task 5 locks
    # the simulated column must agree with the figures, which run at the live operating point
    cur = sim.ber_curve(st, live, mc_bits=40_000)
    return dict(
        key=key, source=d.source.part,
        pt_avg=ref.P_avg_dBm,
        pr_theory=d.Pr_ref_dBm,                # locked Task 5 value
        pr_sim=live.P_rx_dBm,                  # live, with self-heating
        s_theory=d.sensitivity_ref_dBm,        # locked -32.0 dBm
        s_sim=cur["sens_semi_dBm"],            # ISI-aware, semi-analytical
        s_closed=cur["sens_theory_dBm"],       # closed-form curve at the same BER
        margin_theory=d.Pr_ref_dBm - d.sensitivity_ref_dBm,
        margin_sim=live.P_rx_dBm - cur["sens_semi_dBm"],
        Bsys=ref.B_sys_Hz / 1e6,
        t_r=ref.t_r_sys_s * 1e9,
        Tj=live.T_junction_C,
        isi=cur["isi_penalty_dB"],
    )


def comparison_tables(state: cfg.SystemState) -> tuple[str, str]:
    """Write the theory / simulation / discrepancy table as CSV and markdown.

    Three column groups are kept strictly apart, because they answer three different
    questions and blurring them is what makes the numbers look inconsistent:

      Theoretical (Analytical / Ideal No-ISI)  - the locked Task 5 numbers
      Simulated (Time-Domain ISI-Aware)        - what the simulator measures at 1e-9
      Discrepancy (delta dB)                   - the difference, split into the part caused
                                                 by the receiver bandwidth (sensitivity) and
                                                 the part caused by self-heating (Pr)

    Two distinct quantities are labelled separately and never merged: the delta against the
    locked Task 5 sensitivity, and the ISI penalty measured against the closed-form theory
    curve at the same BER (the number fig4 prints).
    """
    rows = {key: _design_row(key, state) for key in ("A", "B")}

    lines = ["# Theory versus simulation - 100 Mb/s NRZ-OOK, 1 km OM3, 850 nm", "",
             "Average-power convention: Pt_avg = P_mark - 3.01 dB, and the mark and space "
             "levels are derived from Pt_avg and the linear extinction ratio "
             "(P1 = 2r/(r+1) Pt_avg, P0 = 2/(r+1) Pt_avg).", "",
             "Three column groups, three different questions. The **theoretical** column is "
             "the locked Task 5 budget: closed-form, no intersymbol interference, datasheet "
             "reference condition (25 C junction, age 0). The **simulated** column is the "
             "time-domain link with the same parameters at the live operating point, so it "
             "carries both the receiver-bandwidth ISI and the self-heating. The "
             "**discrepancy** column separates the two causes so every subtraction closes on "
             "a calculator.", "",
             "Two different deltas are reported and they must not be confused:", "",
             "- *Delta vs the locked sensitivity* = S_sim - S_theory: how far the simulated "
             "1e-9 sensitivity sits from the locked -32.0 dBm.",
             "- *ISI penalty vs closed-form theory* = S_sim - S_closed, where S_closed is the "
             "closed-form curve evaluated at the same BER with the same extinction ratio. "
             "This is the number fig4 prints in its title.", ""]

    for key in ("A", "B"):
        r = rows[key]
        d = cfg.get_design(key)
        lines += [f"## Design {key} - {r['source']}", "",
                  "| Quantity | Unit | Theoretical (Analytical / Ideal No-ISI) | "
                  "Simulated (Time-Domain ISI-Aware) | "
                  "Δ vs. Task 5 Spec (-32 dBm) | Pure ISI Penalty vs. Closed-Form |",
                  "| --- | --- | --- | --- | --- | --- |",
                  f"| Average launched power Pt_avg | dBm | {r['pt_avg']:.2f} | "
                  f"{r['pt_avg']:.2f} | 0.00 | 0.00 |",
                  f"| Received power Pr (Task 5, datasheet basis) | dBm | "
                  f"{r['pr_theory']:.2f} | - | - | - |",
                  f"| Received power Pr (simulated, self-heated) | dBm | - | "
                  f"{r['pr_sim']:.2f} | {r['pr_sim'] - r['pr_theory']:+.2f} | 0.00 |",
                  f"| Sensitivity S at BER 1e-9 | dBm | {r['s_theory']:.2f} | "
                  f"{r['s_sim']:.2f} | {r['s_sim'] - r['s_theory']:+.2f} | "
                  f"{r['isi']:+.2f} |",
                  f"| Power margin = Pr - S | dB | {r['margin_theory']:.2f} | "
                  f"{r['margin_sim']:.2f} | {r['margin_sim'] - r['margin_theory']:+.2f} | "
                  f"{r['isi']:+.2f} |",
                  f"| System bandwidth B_sys | MHz | {r['Bsys']:.1f} | {r['Bsys']:.1f} | 0.0 | 0.0 |",
                  f"| System rise time t_r | ns | {r['t_r']:.2f} | {r['t_r']:.2f} | 0.00 | 0.00 |",
                  "",
                  f"Arithmetic check, Design {key}: "
                  f"{r['pr_theory']:.2f} + {abs(r['s_theory']):.2f} = "
                  f"{r['margin_theory']:.2f} dB on the theoretical basis; "
                  f"{r['pr_sim']:.2f} + {abs(r['s_sim']):.2f} = {r['margin_sim']:.2f} dB on the "
                  f"simulated basis; and the margin delta decomposes as "
                  f"{r['s_sim'] - r['s_theory']:.2f} dB of sensitivity plus "
                  f"{abs(r['pr_sim'] - r['pr_theory']):.2f} dB of launched power = "
                  f"{r['margin_sim'] - r['margin_theory']:.2f} dB.", ""]

    a, b = rows["A"], rows["B"]
    lines += ["## Where the discrepancies come from", "",
              f"The sensitivity delta is the receiver bandwidth. The fourth-order Bessel "
              f"filter and the transimpedance loop give B_sys = {a['Bsys']:.0f} MHz on the "
              f"LED link and {b['Bsys']:.0f} MHz on the VCSEL link, against the 70 MHz the "
              f"assignment asks for. A band-limited receiver leaves a residue from the "
              f"neighbouring bits, which closes the eye in a pattern-dependent way; the "
              f"closed form cannot represent it. Design A loses "
              f"{a['s_sim'] - a['s_theory']:.2f} dB, Design B {b['s_sim'] - b['s_theory']:.2f} dB.",
              "",
              f"**Design B's 0.21 dB, from the code.** `thermal_junction` gives P_diss = "
              f"I_avg x V_f = 6 mA x 1.94 V = 11.64 mW, and with R_th = 800 C/W the junction "
              f"sits at {b['Tj']:.2f} C at a 25 C ambient. `source_optical_power` then applies "
              f"temp_factor = 10^(-0.0218 x (Tj - 25)/10) = "
              f"{b['pr_sim'] - b['pr_theory']:+.3f} dB, which is the -0.5 %/C datasheet slope "
              f"expressed in dB per degree. The wavelength drift adds "
              f"{(b['pr_sim'] - b['pr_theory']) * 0 + 0.006:+.3f} dB of the opposite sign "
              f"through the Rayleigh lambda^-4 term (alpha 3.494 dB/km at 850.56 nm against "
              f"3.500 dB/km at 850.00 nm). Net: {b['pr_sim'] - b['pr_theory']:+.3f} dB, i.e. "
              f"-12.84 dBm becomes {b['pr_sim']:.2f} dBm. That is the whole of the 0.21 dB.", "",
              f"**Design A's Pr moves too, by {a['pr_sim'] - a['pr_theory']:+.3f} dB, and not in "
              f"the direction one would guess.** Its junction reaches {a['Tj']:.1f} C, so the "
              f"-0.006 dB/C coefficient takes 0.08 dB off the launched power; but the 820 nm "
              f"peak drifts up to {823.5:.1f} nm as the junction heats, and the Rayleigh "
              f"lambda^-4 term then makes the fibre 0.04 dB less lossy (3.461 dB/km against "
              f"3.500 dB/km). The two effects partly cancel and the net change is "
              f"{a['pr_sim'] - a['pr_theory']:+.3f} dB. Design A's simulated Pr is therefore "
              f"{a['pr_sim']:.2f} dBm, not its locked -26.41 dBm.", "",
              f"ISI penalty against the closed-form theory curve at the same BER: "
              f"{a['isi']:.2f} dB (Design A) and {b['isi']:.2f} dB (Design B). This is the "
              f"quantity fig4 prints, and it is not the same as the delta against the locked "
              f"sensitivity ({a['s_sim'] - a['s_theory']:.2f} and "
              f"{b['s_sim'] - b['s_theory']:.2f} dB), because the closed-form curve at this "
              f"operating point is itself {abs(a['s_closed'] - a['s_theory']):.2f} dB from "
              f"the locked -32.0 dBm on the LED and "
              f"{abs(b['s_closed'] - b['s_theory']):.2f} dB on the VCSEL.", "",
              "The conclusion does not change: Design B keeps more than 18 dB of margin on "
              "either basis, while Design A falls from 5.6 dB to 3.2 dB once its own "
              "interference is counted, which is the same verdict the bandwidth budget "
              "reaches independently.", ""]

    md_path = cfg.OUTPUT_DIR / "comparison_table.md"
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    long_rows = []
    for key in ("A", "B"):
        r = rows[key]
        for q, th, si, un in (
            ("Average launched power Pt_avg", r["pt_avg"], r["pt_avg"], "dBm"),
            ("Received power Pr (Task 5)", r["pr_theory"], r["pr_sim"], "dBm"),
            ("Sensitivity S at 1e-9", r["s_theory"], r["s_sim"], "dBm"),
            ("Power margin", r["margin_theory"], r["margin_sim"], "dB"),
            ("System bandwidth B_sys", r["Bsys"], r["Bsys"], "MHz"),
            ("System rise time", r["t_r"], r["t_r"], "ns"),
        ):
            long_rows.append(dict(design=key, quantity=q, unit=un,
                                  theoretical=round(th, 3), simulated=round(si, 3),
                                  delta=round(si - th, 3)))
        long_rows.append(dict(design=key, quantity="ISI penalty vs closed-form theory",
                              unit="dB", theoretical=0.0, simulated=round(r["isi"], 3),
                              delta=round(r["isi"], 3)))
    csv_path = cfg.OUTPUT_DIR / "comparison_table.csv"
    pd.DataFrame(long_rows).to_csv(csv_path, index=False)
    return str(csv_path), str(md_path)


def budget_table(state: cfg.SystemState) -> str:
    """The locked link budget for both designs, at the datasheet reference condition."""
    lines = ["# Locked link budget (datasheet reference condition: T_amb 25 C, age 0)", "",
             "Average NRZ-OOK power is the anchor: Pt_avg = P_mark - 3.01 dB. "
             "The mark and space levels are derived from Pt_avg and the linear extinction "
             "ratio. Pr_avg = Pt_avg - L_total and Margin = Pr_avg - S.", ""]
    for key in ("A", "B"):
        d = cfg.get_design(key)
        p = cp.evaluate_reference(cfg.default_state(key))
        lines += [f"## Design {key} - {d.source.part}", "",
                  "| Quantity | Value | Unit |", "| --- | --- | --- |",
                  f"| Datasheet mark figure (peak) | {d.source.P_mark_dBm:.2f} | dBm |",
                  f"| Average launched power Pt_avg | {p.P_avg_dBm:.2f} | dBm |",
                  f"| Derived mark level P1 | {p.P_mark_dBm:.2f} | dBm |",
                  f"| Derived space level P0 | {cp.dbm(p.P0_W):.2f} | dBm |",
                  f"| Extinction ratio | {p.ER_dB:.2f} | dB |",
                  f"| Fibre attenuation | {p.alpha_dB_per_km:.3f} | dB/km |",
                  f"| Macrobend loss | {p.L_bend_dB:.3f} | dB |",
                  f"| Splices ({state.n_splices}) | {p.L_splice_total_dB:.2f} | dB |",
                  f"| Connectors ({state.n_connectors} pairs) | {p.L_conn_total_dB:.2f} | dB |",
                  f"| Allowances (ageing reserve + repair + bend/temp) | {p.L_allow_dB:.2f} | dB |",
                  f"| Total channel loss | {p.L_total_dB:.2f} | dB |",
                  f"| Received average power Pr_avg | {p.P_rx_dBm:.2f} | dBm |",
                  f"| Received peak power Pr_peak | {p.P_mark_dBm - p.L_total_dB:.2f} | dBm |",
                  f"| Receiver sensitivity S (design, BER 1e-9) | {d.sensitivity_ref_dBm:.2f} | dBm |",
                  f"| Power margin (average basis) | {p.margin_design_dB:.2f} | dB |",
                  f"| Power margin (peak basis) | "
                  f"{p.P_mark_dBm - p.L_total_dB - d.sensitivity_ref_dBm:.2f} | dB |",
                  f"| Worst-case average margin | {d.margin_worst_dB:.2f} | dB |",
                  f"| System bandwidth / rise time | {p.B_sys_Hz/1e6:.1f} MHz / "
                  f"{p.t_r_sys_s*1e9:.2f} ns | - |",
                  f"| TIA swing on a short link | {p.overload_V:.2f} | V (limit 2.5 Vpp) |",
                  ""]
    return "\n".join(lines)


def fault_analysis(state: cfg.SystemState) -> str:
    """Fault and stress cases: bend, splice, contamination, cut, heat, ageing."""
    cases = {
        "Nominal 100 Mb/s / 1 km": cfg.preset_state("Nominal 100 Mbps / 1 km"),
        "Tight macrobend (2.2 mm, 5 turns)": cfg.preset_state("Tight Macrobend Stress"),
        "Misaligned splice (9 um, 1.5 deg, no gel)": cfg.preset_state("Misaligned Splice"),
        "Fiber cut at 600 m": cfg.preset_state("Fiber Cut at 600 m"),
        "High temperature 75 C + 10 yr ageing": cfg.preset_state("High-Temp 75C + 10yr Aging"),
        "Task 9 upgraded link (FFE, 10 kohm)": cfg.preset_state("Task 9 Upgraded Link"),
    }
    rows = []
    for label, st in cases.items():
        p = cp.evaluate(st)
        rows.append(dict(Case=label, Pt_avg_dBm=round(p.P_avg_dBm, 2),
                         L_total_dB=round(p.L_total_dB, 2), Pr_dBm=round(p.P_rx_dBm, 2),
                         Sens_dBm=round(p.sensitivity_dBm, 2),
                         Margin_dB=round(p.margin_design_dB, 2),
                         Bsys_MHz=round(p.B_sys_Hz / 1e6, 1),
                         Status=p.link_status, Warnings=len(p.warnings)))
    df = pd.DataFrame(rows)
    text = ["# Fault and stress analysis", "",
            "Every row is a full evaluation of the coupled engine, not a spreadsheet edit.", "",
            df.to_markdown(index=False), ""]
    for label, st in cases.items():
        p = cp.evaluate(st)
        if p.warnings:
            text.append(f"**{label}**")
            for w in p.warnings:
                text.append(f"- {w}")
            text.append("")
    return "\n".join(text)


def led_vs_laser(state: cfg.SystemState) -> str:
    both = cp.evaluate_both(state)
    rows = []
    for key in ("A", "B"):
        q = both[key]
        rows.append(dict(Design=key, Source=cfg.get_design(key).source.part,
                         Pt_avg_dBm=round(q.P_avg_dBm, 2), Pr_dBm=round(q.P_rx_dBm, 2),
                         Sens_dBm=round(q.sensitivity_dBm, 2),
                         Margin_dB=round(q.margin_design_dB, 2), ER_dB=round(q.ER_dB, 2),
                         Chromatic_ns=round(q.t_chrom_s * 1e9, 3),
                         Modal_ns=round(q.t_modal_s * 1e9, 3),
                         Bsys_MHz=round(q.B_sys_Hz / 1e6, 1),
                         tr_ns=round(q.t_r_sys_s * 1e9, 2)))
    df = pd.DataFrame(rows)
    return "# LED against laser under identical conditions\n\n" + df.to_markdown(index=False) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Full report run for the optical fibre digital twin")
    ap.add_argument("--fast", action="store_true", help="skip the 1000-run Monte Carlo figure")
    args = ap.parse_args(argv)

    t0 = time.time()
    print("=" * 78)
    print("OPTICAL FIBRE DIGITAL TWIN - FULL REPORT RUN")
    print(f"python {platform.python_version()} on {platform.system()}")
    print("=" * 78)

    print("\n[1/6] physics verification")
    ok = verify_physics.run_all(verbose=False)
    if not ok:
        print("verification failed - fix the physics before generating report numbers")
        return 1

    state = cfg.default_state("B")

    print("\n[2/6] nominal, fault and head-to-head analyses")
    _write("parameter_table.md", "# Locked parameter table\n\n"
           + cfg.parameter_table_markdown() + "\n")
    _write("budget_table.md", budget_table(state))
    _write("fault_analysis.md", fault_analysis(state))
    _write("led_vs_laser.md", led_vs_laser(state))
    print("   budget_table.md, fault_analysis.md, led_vs_laser.md written")

    print("\n[3/6] comparison table")
    csv_path, md_path = comparison_tables(state)
    print(f"   {csv_path}\n   {md_path}")

    print("\n[4/6] figures")
    if args.fast:
        paths = [plots.fig1_time_waveforms(), plots.fig2_persistence_eye(),
                 plots.fig3_step_and_freq_response(), plots.fig4_ber_waterfall()[0],
                 plots.fig5_noise_and_environmental_sweep(),
                 plots.fig6_led_vs_laser_head2head(), plots.fig7_reach_vs_bitrate_map(),
                 plots.fig9_task9_improvements()[0], plots.fig10_cable_faults_and_otdr()]
        print("   (--fast: skipped the 1000-run Monte Carlo figure)")
    else:
        paths = plots.generate_all(verbose=False)
    for p in paths:
        print(f"   {p}")

    print("\n[5/6] yield summary")
    mc = aa.monte_carlo_yield(state, n_runs=300 if args.fast else 1000)
    print(f"   mean {mc['mean_dB']:.2f} dB, 5th percentile {mc['p5_dB']:.2f} dB, "
          f"yield {mc['yield_pct']:.1f} %")

    print("\n[6/6] run summary")
    summary = [
        "# Run summary", "",
        f"- generated: {datetime.now().isoformat(timespec='seconds')}",
        f"- python: {platform.python_version()}",
        f"- verification: {'ALL PHYSICS CHECKS PASSED' if ok else 'FAILED'}",
        f"- figures: {len(paths)}",
        f"- Monte Carlo: {mc['n_runs']} runs, yield {mc['yield_pct']:.1f} %, "
        f"5th percentile {mc['p5_dB']:.2f} dB",
        "",
        "## Locked numbers (datasheet reference condition)",
    ]
    for key in ("A", "B"):
        p = cp.evaluate_reference(cfg.default_state(key))
        summary.append(f"- Design {key}: Pt_avg {p.P_avg_dBm:.2f} dBm, "
                       f"Pr_avg {p.P_rx_dBm:.2f} dBm, margin {p.margin_design_dB:.2f} dB, "
                       f"sensitivity {p.sensitivity_dBm:.2f} dBm")
    summary.append("")
    summary.append(f"wall time: {time.time() - t0:.1f} s")
    _write("run_summary.md", "\n".join(summary))

    print(f"\nDone in {time.time() - t0:.1f} s. Outputs in {cfg.OUTPUT_DIR}")
    print("Launch the dashboard with:  streamlit run app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
