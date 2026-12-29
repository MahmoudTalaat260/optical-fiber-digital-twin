"""
plots.py
========
Ten publication-quality 300 dpi report figures, written into ``outputs/``.

    fig1_time_waveforms.png          signal chain: PRBS -> optical TX -> noisy RX -> recovered
    fig2_persistence_eye.png         oscilloscope persistence eye with eye metrics
    fig3_step_and_freq_response.png  cascaded step response and -3 dB bandwidth, theory vs sim
    fig4_ber_waterfall.png           theory / Monte-Carlo / semi-analytical BER vs received power
    fig5_noise_and_environmental_sweep.png  noise breakdown + temperature and ageing sweep
    fig6_led_vs_laser_head2head.png  Design A against Design B, eyes and dispersion split
    fig7_reach_vs_bitrate_map.png    attenuation-limited vs dispersion-limited design space
    fig8_monte_carlo_yield.png       1000-run margin histogram and yield
    fig9_task9_improvements.png      Task 9 upgrades: sensitivity gain and BER shift
    fig10_cable_faults_and_otdr.png  bend/splice curves and OTDR traces for four cable states

Every figure is computed from the live modules, so regenerating after a parameter change
gives a consistent report.
"""

from __future__ import annotations

import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from matplotlib.colors import LogNorm

import config as cfg
import coupled_physics as cp
import simulator as sim
import advanced_analysis as aa

OUT = cfg.OUTPUT_DIR
DPI = 300

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.grid": True,
    "grid.alpha": 0.30,
    "grid.linewidth": 0.5,
    "axes.linewidth": 0.7,
    "lines.linewidth": 1.3,
    "legend.fontsize": 8,
    "legend.framealpha": 0.85,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": DPI,
    "figure.dpi": 110,
    "axes.axisbelow": True,
})

C_A = "#e07b00"      # Design A (LED)
C_B = "#1f6feb"      # Design B (VCSEL)
C_T = "#111111"      # theory
C_S = "#d62728"      # simulation / penalty


def _save(fig, name: str) -> str:
    path = OUT / name
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def _state(key: str, **kw) -> cfg.SystemState:
    st = cfg.default_state(key)
    return st.copy(**kw) if kw else st


def _eye_density(ax, wave_mV: np.ndarray, sps: int, bins=(300, 240), cmap="inferno",
                 upsample: int = 6):
    """Scope-style persistence eye: a 2D histogram rendered with imshow on a log scale.

    Each 2-UI slice is interpolated to ``upsample`` times the sample rate before histogramming,
    otherwise a 32 samples/bit waveform leaves empty columns and the eye looks like a comb
    instead of a continuous persistence trace.
    """
    seg = 2 * sps
    n_seg = wave_mV.size // seg - 1
    t_src = np.arange(seg)
    t_up = np.linspace(0.0, seg - 1.0, seg * upsample)
    traces = np.stack([np.interp(t_up, t_src, wave_mV[k * seg:(k + 1) * seg])
                       for k in range(n_seg)])
    H, xe, ye = np.histogram2d(np.tile(t_up / sps, n_seg), traces.ravel(), bins=bins)
    ax.imshow(H.T, origin="lower", aspect="auto", extent=[0.0, 2.0, ye[0], ye[-1]],
              cmap=cmap, norm=LogNorm(vmin=1, vmax=max(float(H.max()), 2.0)),
              interpolation="nearest")
    return H


# --------------------------------------------------------------------------------------
# Figure 1 - time-domain signal chain
# --------------------------------------------------------------------------------------
def fig1_time_waveforms(state: cfg.SystemState | None = None, name="fig1_time_waveforms.png"):
    st = state or _state("B")
    p = cp.evaluate(st)
    r = sim.run_link(st, p, with_noise=True, with_ffe=False)
    sps = r.sps
    n_show = min(40 * sps, r.bits.size * sps)
    t_ns = r.t_s[:n_show] * 1e9

    fig, ax = plt.subplots(4, 1, figsize=(7.2, 8.4), sharex=True,
                           gridspec_kw=dict(height_ratios=[1, 1.1, 1.3, 1]))
    ax[0].step(t_ns, r.x_nrz[:n_show], where="post", color="k")
    ax[0].set_ylabel("Data")
    ax[0].set_ylim(-0.2, 1.35)
    ax[0].set_title(f"(a) PRBS-11 NRZ-OOK data at {st.Rb_Mbps:.0f} Mb/s")

    ax[1].plot(t_ns, r.p_tx_W[:n_show] * 1e3, color=C_S)
    ax[1].set_ylabel("P (mW)")
    ax[1].set_title(f"(b) Optical power launched by {cfg.get_design(st.design).source.part} "
                    f"(average {p.P_avg_dBm:.2f} dBm, ER {p.ER_dB:.1f} dB)")

    ax[2].plot(t_ns, r.v_out_V[:n_show] * 1e3, color=C_B, lw=0.9, alpha=0.55,
               label="noiseless")
    ax[2].plot(t_ns, r.v_noisy_V[:n_show] * 1e3, color=C_T, lw=0.7, label="with receiver noise")
    ax[2].axhline(r.threshold_A * 1e3, color=C_S, ls="--", lw=1.0,
                  label=f"optimal threshold {r.threshold_A*1e3:.1f} mV")
    ax[2].set_ylabel("TIA output (mV)")
    ax[2].legend(loc="upper right", ncol=3)
    ax[2].set_title(f"(c) Received eye after 1 km and the receiver chain "
                    f"(Pr {p.P_rx_dBm:.2f} dBm)")

    dec = np.repeat(r.decisions, sps)
    ax[3].step(t_ns, dec[:n_show], where="post", color="#2ca02c", label="recovered")
    ax[3].step(t_ns, r.x_nrz[:n_show] + 0.06, where="post", color="k", ls=":",
               label="transmitted")
    errs = np.where(r.decisions != r.bits)[0]
    if errs.size:
        ax[3].plot(errs[errs < n_show // sps] * st.sps * r.dt_s * 1e9, np.full(
            min(errs.size, n_show // sps), 1.22), "x", color=C_S, ms=6, label="bit errors")
    ax[3].set_ylim(-0.2, 1.45)
    ax[3].set_ylabel("Decision")
    ax[3].set_xlabel("Time (ns)")
    ax[3].legend(loc="upper right", ncol=3)
    ax[3].set_title(f"(d) Recovered data: {r.errors} errors in {r.bits.size} bits "
                    f"(semi-analytical BER {r.ber_semi:.1e})")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 2 - persistence eye
# --------------------------------------------------------------------------------------
def fig2_persistence_eye(state: cfg.SystemState | None = None, name="fig2_persistence_eye.png"):
    st = state or _state("B")
    p = cp.evaluate(st)
    r = sim.run_link(st, p, with_noise=True, with_ffe=False)
    sps = r.sps
    seg = 2 * sps
    wave = r.v_noisy_V * 1e3
    shift = (r.phase_samples + sps // 2) % sps   # eye centre -> t = 0.5, 1.5 UI
    wave = np.roll(wave, -shift)
    n_seg = wave.size // seg - 1
    traces = np.stack([wave[k * seg:(k + 1) * seg] for k in range(n_seg)])
    tt = np.arange(seg) / sps

    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    H = _eye_density(ax, wave, sps)
    sm = plt.cm.ScalarMappable(cmap="inferno",
                               norm=LogNorm(vmin=1, vmax=max(float(H.max()), 2.0)))
    fig.colorbar(sm, ax=ax, label="sample density (log)")
    eye = r.eye
    ax.axhline(r.threshold_A * 1e3, color="#39ff88", ls="--", lw=1.0,
               label=f"threshold {r.threshold_A*1e3:.1f} mV (optimal)")
    ax.axhline(r.threshold_mid_A * 1e3, color="#58a6ff", ls=":", lw=1.0,
               label=f"midpoint {r.threshold_mid_A*1e3:.1f} mV")
    ax.annotate("", xy=(0.5, eye["mu1"] * 1e3), xytext=(0.5, eye["mu0"] * 1e3),
                arrowprops=dict(arrowstyle="<->", color="#1f2328", lw=1.1))
    ax.text(0.54, 0.5 * (eye["mu1"] + eye["mu0"]) * 1e3,
            f"eye height {eye['height']*1e3:.1f} mV", color="#1f2328", fontsize=8,
            bbox=dict(fc="white", alpha=0.80, ec="none", pad=1.5))
    txt = (f"Q (eye)  {eye['q']:.1f}      eye width  {eye['width_ui']:.2f} UI      "
           f"DJ  {eye['dj_ui']*1e3:.1f} mUI      RJ  {eye['rj_ui']*1e3:.1f} mUI\n"
           f"eye height  {eye['height']*1e3:.1f} mV      EOP  {eye['eop_dB']:.2f} dB      "
           f"ER penalty  {eye['er_penalty_dB']:.2f} dB")
    ax.set_xlim(0, 2)
    ax.set_xlabel("Time (bit periods)")
    ax.set_ylabel("TIA output (mV)")
    ber_txt = "BER < 1e-16" if r.ber_semi <= 0 else f"BER = {r.ber_semi:.1e}"
    ax.set_title(f"Persistence eye diagram - {cfg.get_design(st.design).label}, "
                 f"Pr = {p.P_rx_dBm:.2f} dBm, {ber_txt}")
    # nothing is drawn over the data or over the axis labels: the bottom margin is reserved
    # first, then the statistics box sits under the tick labels and the legend under that
    fig.subplots_adjust(bottom=0.30, top=0.90)
    ax.text(0.0, -0.22, txt, transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="0.6", lw=0.6))
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.36), ncol=2, frameon=False,
              fontsize=7.5, borderaxespad=0.0)
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 3 - step and frequency response
# --------------------------------------------------------------------------------------
def fig3_step_and_freq_response(name="fig3_step_and_freq_response.png"):
    fig, ax = plt.subplots(1, 2, figsize=(7.6, 3.2))
    for key, colour in (("A", C_A), ("B", C_B)):
        b = aa.step_benchmark(_state(key))
        t = b["t_step"] * 1e9
        m = (t > -3) & (t < 25)
        ax[0].plot(t[m], b["step"][m], color=colour,
                   label=f"{key}: t_r {b['t_rise_sim_ns']:.2f} ns (budget "
                         f"{b['t_rise_budget_ns']:.2f} ns)")
        ax[1].semilogx(b["f_Hz"][1:] / 1e6, b["mag_dB"][1:], color=colour,
                       label=f"{key}: B {b['B_sim_MHz']:.0f} MHz (engine {b['B_engine_MHz']:.0f} MHz)")
    ax[0].axhline(0.1, color="gray", lw=0.6, ls="--")
    ax[0].axhline(0.9, color="gray", lw=0.6, ls="--")
    ax[0].set_xlim(-3, 25)
    ax[0].set_xlabel("Time (ns)")
    ax[0].set_ylabel("Normalised output")
    ax[0].set_title("(a) Cascaded step response, 10-90 % rise time")
    ax[0].legend(loc="lower right")
    ax[1].axhline(-3, color=C_S, ls="--", lw=0.9)
    ax[1].axvline(70, color="k", ls=":", lw=0.9)
    ax[1].text(74, 1.0, "70 MHz requirement", fontsize=7.5)
    ax[1].set_xlim(1, 2000)
    ax[1].set_ylim(-35, 4)
    ax[1].set_xlabel("Frequency (MHz)")
    ax[1].set_ylabel("|H| (dB)")
    ax[1].set_title("(b) End-to-end frequency response")
    ax[1].legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 4 - BER waterfall
# --------------------------------------------------------------------------------------
def fig4_ber_waterfall(state: cfg.SystemState | None = None, name="fig4_ber_waterfall.png",
                       show: bool = True):
    st = state or _state("B")
    p = cp.evaluate(st)
    cur = sim.ber_curve(st, p)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    ax.semilogy(cur["p_dBm"], cur["theory"], color=C_T, ls="--",
                label="closed-form theory (live ER, no ISI)")
    ax.semilogy(cur["p_dBm"], cur["semi"], color=C_B,
                label="semi-analytical, ISI aware")
    ok = (np.isfinite(cur["mc"]) & (cur["mc"] > 0) & (cur["mc"] < 0.4)
          & np.isfinite(cur["mc_ci95"]))
    if ok.any():
        yerr = np.minimum(cur["mc_ci95"][ok], 0.6 * cur["mc"][ok])
        ax.errorbar(cur["p_dBm"][ok], cur["mc"][ok], yerr=yerr, fmt="o",
                    ms=4, color=C_S, capsize=2, label="Monte-Carlo (95 % CI)")
    ax.axhline(1e-9, color=C_S, lw=1.0)
    ax.text(0.03, 0.5, "target BER = 1e-9", color=C_S, fontsize=8, transform=ax.transAxes)
    s_semi = cur["sens_semi_dBm"]
    if np.isfinite(s_semi):
        ax.axvline(s_semi, color=C_B, ls=":", lw=1.0)
        ax.text(s_semi + 0.2, 1e-13, f"sensitivity {s_semi:.2f} dBm", color=C_B, fontsize=8,
                rotation=90, va="bottom")
    # the operating point is far right of the sensitivity window (BER below 1e-16), so it is
    # marked with an edge arrow rather than an axis line that would stretch the canvas
    margin_txt = (f"operating point  Pr = {p.P_rx_dBm:.2f} dBm\n"
                  f"margin {p.P_rx_dBm - s_semi:.1f} dB  (off-scale right)")
    ax.annotate(margin_txt, xy=(1.0, 0.62), xycoords="axes fraction",
                xytext=(0.965, 0.62), textcoords="axes fraction",
                ha="right", va="center", color="#2ca02c", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.1))
    if np.isfinite(s_semi):
        ax.text(0.03, 0.30, f"ISI penalty {cur['isi_penalty_dB']:.2f} dB  |  "
                            f"sensitivity {s_semi:.2f} dBm", transform=ax.transAxes,
                color="#6a3d9a", fontsize=8)
    ax.set_ylim(1e-16, 0.6)
    if np.isfinite(s_semi):
        ax.set_xlim(s_semi - 5.0, s_semi + 2.5)
    else:
        ax.set_xlim(cur["p_dBm"][0], cur["p_dBm"][-1])
    ax.set_xlabel("Average received optical power (dBm)")
    ax.set_ylabel("Bit error rate")
    ax.set_title(f"BER waterfall - {cfg.get_design(st.design).label}, "
                 f"ISI penalty {cur['isi_penalty_dB']:.2f} dB")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, name), cur


# --------------------------------------------------------------------------------------
# Figure 5 - noise breakdown and environmental sweep
# --------------------------------------------------------------------------------------
def fig5_noise_and_environmental_sweep(name="fig5_noise_and_environmental_sweep.png"):
    fig = plt.figure(figsize=(7.6, 6.8))
    gs = gridspec.GridSpec(2, 2, height_ratios=[1, 1.15], hspace=0.54, wspace=0.3)

    ax0 = fig.add_subplot(gs[0, 0])
    p = cp.evaluate(_state("B"))
    comps = {
        "shot (mark)": p.noise.shot_mark, "shot (space)": p.noise.shot_space,
        "dark": p.noise.dark, "thermal": p.noise.thermal, "TIA enC": p.noise.tia,
        "RIN": p.noise.rin_mark, "ambient": p.noise.ambient, "EMI": p.noise.emi,
    }
    names = list(comps)
    vals = np.array([comps[k] for k in names]) * 1e9
    cols = [C_S if v == vals.max() else "#8b949e" for v in vals]
    ax0.bar(range(len(names)), vals, color=cols)
    ax0.set_yscale("log")
    ax0.set_xticks(range(len(names)))
    ax0.set_xticklabels(names, fontsize=7, rotation=30, ha="right")
    ax0.set_ylabel("RMS input-referred noise (nA)")
    ax0.set_title(f"(a) Noise breakdown at Pr {p.P_rx_dBm:.1f} dBm\n"
                  f"dominant: {p.noise.dominant()}")

    ax1 = fig.add_subplot(gs[0, 1])
    for key, colour in (("A", C_A), ("B", C_B)):
        ages = [0, 5, 10, 15]
        vals = [cp.evaluate(_state(key, age_years=a)).margin_design_dB for a in ages]
        ax1.plot(ages, vals, "o-", color=colour, label=f"Design {key}")
    ax1.axhline(3.0, color=C_S, ls="--", lw=1.0)
    ax1.text(0.2, 3.4, "3 dB requirement", color=C_S, fontsize=7.5)
    ax1.set_xlabel("Operating age (years)")
    ax1.set_ylabel("Design margin (dB)")
    ax1.set_title("(b) Margin versus ageing")
    ax1.legend(loc="center right", fontsize=7.5)

    ax2 = fig.add_subplot(gs[1, :])
    temps = np.arange(-10, 86, 5)
    for key, colour in (("A", C_A), ("B", C_B)):
        sens = [cp.evaluate(_state(key, T_amb_C=T)).sensitivity_dBm for T in temps]
        marg = [cp.evaluate(_state(key, T_amb_C=T)).margin_design_dB for T in temps]
        ax2.plot(temps, marg, "-", color=colour, label=f"{key}: margin")
        ax2.plot(temps, sens, "--", color=colour, alpha=0.65, label=f"{key}: sensitivity")
    ax2.axhline(3.0, color=C_S, ls=":", lw=1.0)
    ax2.set_xlabel("Ambient temperature (C)")
    ax2.set_ylabel("dB")
    ax2.set_title("(c) Sensitivity and margin across the -10 to 85 C ambient range")
    ax2.legend(ncol=4, fontsize=7.5, loc="center right")
    fig.suptitle("Noise and environmental stress", fontsize=10.5, y=0.98)
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 6 - LED versus laser
# --------------------------------------------------------------------------------------
def fig6_led_vs_laser_head2head(name="fig6_led_vs_laser_head2head.png"):
    fig = plt.figure(figsize=(7.6, 6.6))
    gs = gridspec.GridSpec(2, 2, hspace=0.62, wspace=0.30)
    curves = {}
    for i, (key, colour) in enumerate((("A", C_A), ("B", C_B))):
        st = _state(key)
        p = cp.evaluate(st)
        r = sim.run_link(st, p, with_noise=True, with_ffe=False)
        sps = r.sps
        seg = 2 * sps
        wave = np.roll(r.v_noisy_V * 1e3, -((r.phase_samples + sps // 2) % sps))
        n_seg = wave.size // seg - 1
        traces = np.stack([wave[k * seg:(k + 1) * seg] for k in range(n_seg)])
        ax = fig.add_subplot(gs[0, i])
        _eye_density(ax, wave, sps, bins=(220, 180))
        ax.set_title(f"({'ab'[i]}) {cfg.get_design(key).label}")
        ax.set_xlabel("Time (UI)")
        ax.set_ylabel("TIA output (mV)")
        # the metrics live under the axes so they never sit on the data
        ax.text(0.0, -0.24, f"Pr {p.P_rx_dBm:.1f} dBm    Q {r.eye['q']:.1f}    "
                            f"height {r.eye['height']*1e3:.1f} mV",
                transform=ax.transAxes, fontsize=7.5, va="top",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", lw=0.6))
        curves[key] = sim.ber_curve(st, p, p_grid_dbm=np.arange(-38, -14.01, 0.5),
                                    mc_bits=30_000)

    ax2 = fig.add_subplot(gs[1, 0])
    labels = ["modal", "chromatic"]
    x = np.arange(2)
    max_disp = 0.0
    for i, (key, colour) in enumerate((("A", C_A), ("B", C_B))):
        p = cp.evaluate(_state(key))
        vals = [p.t_modal_s * 1e9, p.t_chrom_s * 1e9]
        max_disp = max(max_disp, max(vals))
        ax2.bar(x + (i - 0.5) * 0.36, vals, width=0.34, color=colour,
                label=f"{key} (B_F {p.B_F_Hz/1e6:.0f} MHz)")
        for xi, v in zip(x + (i - 0.5) * 0.36, vals):
            ax2.text(xi, v + 0.06, f"{v:.2f}", ha="center", fontsize=7)
    ax2.set_ylim(0, max_disp * 1.16)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("RMS pulse spread (ns)")
    ax2.set_title("(c) Dispersion split: the LED is chromatic-limited")
    ax2.legend(fontsize=7.5)

    ax3 = fig.add_subplot(gs[1, 1])
    for key, colour in (("A", C_A), ("B", C_B)):
        c = curves[key]
        ax3.semilogy(c["p_dBm"], c["semi"], color=colour,
                     label=f"{key}: sens {c['sens_semi_dBm']:.2f} dBm")
    ax3.axhline(1e-9, color=C_S, ls="--", lw=1.0)
    ax3.set_xlabel("Average received power (dBm)")
    ax3.set_ylabel("BER")
    ax3.set_ylim(1e-16, 0.6)
    ax3.set_title("(d) BER head-to-head")
    ax3.legend(fontsize=7.5, loc="lower left")
    fig.suptitle("Design A (LED) versus Design B (VCSEL)", fontsize=10.5, y=0.98)
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 7 - reach versus bit rate
# --------------------------------------------------------------------------------------
def fig7_reach_vs_bitrate_map(name="fig7_reach_vs_bitrate_map.png"):
    mp = aa.design_space_map(_state("B"), n_L=18, n_Rb=18)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.9), sharey=True, layout="constrained")
    for ax, key, colour in ((axes[0], "A", C_A), (axes[1], "B", C_B)):
        dd = mp["designs"][key]
        X, Y = np.meshgrid(mp["L_km"], mp["Rb_Mbps"])
        cs = ax.pcolormesh(X, Y, dd["margin_dB"], cmap="viridis", shading="auto",
                           vmin=-10, vmax=30)
        ax.set_yscale("log")
        ax.contour(X, Y, dd["margin_dB"], levels=[0, 3], colors=["w", "r"], linewidths=0.9)
        ax.plot(dd["reach_att_km"], mp["Rb_Mbps"], color="w", lw=1.4, ls="-",
                label="attenuation limit (3 dB)")
        ax.plot(dd["reach_disp_km"], mp["Rb_Mbps"], color="#ff7b7b", lw=1.2, ls="--",
                label="dispersion limit (3 dB ISI)")
        ax.plot([1.0], [100.0], marker="*", ms=14, color="#ffd166", mec="k",
                label="operating point 100 Mb/s, 1 km")
        ax.set_xlabel("Fibre length (km)")
        ax.set_title(f"Design {key}: {cfg.get_design(key).source.part}")
        ax.legend(fontsize=6.5, loc="lower left")
    axes[0].set_ylabel("Bit rate (Mb/s)")
    cb = fig.colorbar(cs, ax=axes, label="power margin at BER 1e-9 (dB)")
    fig.suptitle("Attenuation-limited versus dispersion-limited design space", fontsize=10)
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# Figure 8 - Monte Carlo yield
# --------------------------------------------------------------------------------------
def fig8_monte_carlo_yield(state: cfg.SystemState | None = None, n_runs: int = 1000,
                           name="fig8_monte_carlo_yield.png"):
    st = state or _state("B")
    mc = aa.monte_carlo_yield(st, n_runs=n_runs)
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.5),
                           gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax[0].hist(mc["margins_dB"], bins=42, color=C_B, alpha=0.85, edgecolor="white", lw=0.4)
    ax[0].axvline(0.0, color=C_S, lw=1.4, label="0 dB failure line")
    ax[0].axvline(mc["p5_dB"], color="#6a3d9a", ls="--", lw=1.2,
                  label=f"5th percentile {mc['p5_dB']:.2f} dB")
    ax[0].axvline(mc["mean_dB"], color="k", ls=":", lw=1.0,
                  label=f"mean {mc['mean_dB']:.2f} dB")
    ax[0].set_xlabel("Power margin (dB)")
    ax[0].set_ylabel("Runs")
    ax[0].set_title(f"(a) {n_runs}-run tolerance Monte Carlo")
    ax[0].legend(fontsize=7.5)

    ax[1].scatter(mc["temps_C"], mc["margins_dB"], s=5, alpha=0.35, color=C_A)
    ax[1].axhline(0.0, color=C_S, lw=1.2)
    ax[1].set_xlabel("Ambient temperature (C)")
    ax[1].set_ylabel("Margin (dB)")
    ax[1].set_title(f"(b) Yield {mc['yield_pct']:.1f} %, degraded "
                    f"{mc['degraded_pct']:.1f} %\nworst {mc['worst_dB']:.2f} dB")
    fig.tight_layout()
    return _save(fig, name), mc


# --------------------------------------------------------------------------------------
# Figure 9 - Task 9 upgrades
# --------------------------------------------------------------------------------------
def fig9_task9_improvements(name="fig9_task9_improvements.png"):
    up = aa.task9_upgrades(_state("B"))
    rows = up["rows"]
    labels = [r["label"].split(":")[0] if ":" in r["label"] else r["label"] for r in rows]
    gains = [r["margin_gain_dB"] for r in rows]
    ffe = [r["ffe_gain_dB"] for r in rows]

    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.6),
                           gridspec_kw=dict(width_ratios=[1.25, 1]))
    y = np.arange(len(rows))
    ax[0].barh(y, gains, color=[C_B if g > 0 else "#8b949e" for g in gains])
    ax[0].set_yticks(y)
    ax[0].set_yticklabels([l.replace("Baseline (design as specified)", "Baseline")
                           for l in labels], fontsize=7)
    for yi, g in zip(y, gains):
        ax[0].text(g + 0.03, yi, f"{g:+.2f} dB", va="center", fontsize=7)
    ax[0].set_xlim(min(0.0, min(gains) * 1.2), max(max(gains) * 1.28, 0.5))
    ax[0].axvline(0, color="k", lw=0.8)
    ax[0].set_xlabel("Margin gain versus baseline (dB)")
    ax[0].set_title("(a) Task 9 upgrade benchmark")

    # before/after the equaliser: the interference is a deterministic eye closure, so the
    # honest comparison is the normalised eye opening at the sampling instant
    rows_eye = []
    for key in ("A", "B"):
        st1 = _state(key, ffe_taps=5)
        r1 = sim.run_link(st1, cp.evaluate(st1), with_noise=False, with_ffe=True)
        rows_eye.append((key, r1.ffe["eye_before"], r1.ffe["eye_after"], r1.ffe["gain_dB"]))
    x = np.arange(len(rows_eye))
    w = 0.34
    before = [r[1] * 100 for r in rows_eye]
    after = [r[2] * 100 for r in rows_eye]
    ax[1].bar(x - w / 2, before, w, color="#8b949e", label="before FFE")
    ax[1].bar(x + w / 2, after, w, color=C_B, label="after FFE")
    for xi, b, a, r in zip(x, before, after, rows_eye):
        ax[1].text(xi - w / 2, b + 1.5, f"{b:.0f}%", ha="center", fontsize=7.5)
        ax[1].text(xi + w / 2, a + 1.5, f"{a:.0f}%", ha="center", fontsize=7.5)
        ax[1].text(xi + w / 2, a + 8.0, f"{r[3]:+.2f} dB", ha="center", fontsize=8,
                   color=C_B, weight="bold")
    ax[1].set_xticks(x)
    ax[1].set_xticklabels([f"Design {r[0]}" for r in rows_eye])
    ax[1].set_ylim(0, 120)
    ax[1].set_ylabel("Normalised eye opening (%)")
    ax[1].set_title("(b) 5-tap MMSE FFE: interference recovered at the sampling instant")
    ax[1].legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2,
                 frameon=False, borderaxespad=0.0)
    fig.tight_layout()
    return _save(fig, name), up


# --------------------------------------------------------------------------------------
# Figure 10 - cable faults and OTDR
# --------------------------------------------------------------------------------------
def fig10_cable_faults_and_otdr(name="fig10_cable_faults_and_otdr.png"):
    st = _state("B")
    d = cfg.get_design("B")
    fig, ax = plt.subplots(1, 2, figsize=(7.8, 3.6))

    radii = np.linspace(1.0, 40.0, 240)
    losses = [cp.evaluate(st.copy(R_bend_mm=r)).L_bend_dB for r in radii]
    ax[0].semilogy(radii, np.maximum(losses, 1e-4), color=C_B, label="macrobend loss")
    ax[0].axvline(d.fiber.R_critical_mm, color=C_S, ls="--", lw=1.1,
                  label=f"optical critical radius {d.fiber.R_critical_mm:.2f} mm")
    ax[0].axvline(cfg.coupling("mechanical_safe_bend_radius"), color="#6a3d9a", ls=":",
                  lw=1.1, label="15 mm mechanical minimum")
    ax[0].axhline(3.0, color="#2ca02c", ls="-.", lw=0.9)
    ax[0].set_xlabel("Bend radius (mm)")
    ax[0].set_ylabel("Bend loss (dB)")
    ax[0].set_title("(a) Macrobend loss versus radius")
    ax[0].legend(fontsize=6.8, loc="upper right")

    ax2 = ax[0].twinx()
    dxs = np.linspace(0.0, 12.0, 120)
    spl = [cp.evaluate(st.copy(splice_dx_um=x)).L_splice_each_dB for x in dxs]
    ax2.plot(dxs, spl, color=C_A, ls="-", lw=1.0, alpha=0.8, label="splice loss (right axis)")
    ax2.set_ylabel("Splice loss per joint (dB)", color=C_A)
    ax2.tick_params(axis="y", colors=C_A)
    ax2.grid(False)
    ax2.legend(fontsize=6.8, loc="center right")

    variants = {
        "Healthy": st.copy(fault_mode="healthy"),
        "Tight bend 2.2 mm": st.copy(fault_mode="healthy", R_bend_mm=2.2, N_turns=5),
        "Bad splice 9 um": st.copy(fault_mode="healthy", splice_dx_um=9.0,
                                   splice_dtheta_deg=1.5, index_gel=False),
        "Cut at 600 m": st.copy(fault_mode="cut", z_cut_m=600.0),
    }
    colours = ["#2ca02c", C_A, "#ff7f0e", C_S]
    for (label, s2), colour in zip(variants.items(), colours):
        tr = cp.otdr_trace(s2, d, cp.evaluate(s2))
        ax[1].plot(tr["z"], tr["trace_dBm"], color=colour, lw=1.1, label=label)
        for e in tr["reflections"]:
            idx = int(np.argmin(np.abs(tr["z"] - e["z"])))
            base = tr["trace_dBm"][idx]
            ax[1].plot([e["z"], e["z"]], [base, base + e["height_dB"]], color=colour, lw=1.0)
    ax[1].set_xlabel("Distance (m)")
    ax[1].set_ylabel("Backscattered power (dBm)")
    ax[1].set_title("(b) OTDR traces: healthy, bend, splice, cut")
    ax[1].legend(fontsize=6.8, loc="lower left")
    fig.tight_layout()
    return _save(fig, name)


# --------------------------------------------------------------------------------------
# All figures
# --------------------------------------------------------------------------------------
def generate_all(verbose: bool = True) -> list[str]:
    paths = []
    jobs = [
        ("fig1", fig1_time_waveforms),
        ("fig2", fig2_persistence_eye),
        ("fig3", fig3_step_and_freq_response),
        ("fig4", lambda: fig4_ber_waterfall()[0]),
        ("fig5", fig5_noise_and_environmental_sweep),
        ("fig6", fig6_led_vs_laser_head2head),
        ("fig7", fig7_reach_vs_bitrate_map),
        ("fig8", lambda: fig8_monte_carlo_yield()[0]),
        ("fig9", lambda: fig9_task9_improvements()[0]),
        ("fig10", fig10_cable_faults_and_otdr),
    ]
    for tag, fn in jobs:
        path = fn()
        paths.append(path)
        if verbose:
            print(f"  {tag}: {path}")
    return paths


if __name__ == "__main__":
    print("generating the ten report figures")
    for p in generate_all():
        print("  ", p)
