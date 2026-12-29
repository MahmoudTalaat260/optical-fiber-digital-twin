"""
app.py
======
Interactive 3D digital twin and optical oscilloscope dashboard (Streamlit).

Run with::

    streamlit run app.py

Sidebar: four collapsible panels exposing every real-world variable (source and drive,
cable plant and mechanical faults, environment and receiver, Task 9 equaliser) plus the
one-click defence presets.

Top strip: live KPIs - received power, margin, junction temperature and wavelength, system
bandwidth, Q-factor, simulated BER and a PASS / DEGRADED / LINK DOWN badge, with the
engineering warnings underneath.

Five tabs:
    1. 3D Optical Cable & Fault Lab      - 3D tube, ray leakage, OTDR, loss waterfall
    2. Live Optical Oscilloscope         - waveforms, persistence eye, coupled variable table
    3. Noise, BER & Thermal Stress       - BER waterfall, noise breakdown, T/age sweeps
    4. Design Space & LED vs Laser       - head-to-head and the reach/bit-rate map
    5. Yield, Task 9 Upgrades & Export   - Monte Carlo yield, upgrade comparator, CSV/MD
"""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd
import streamlit as st

import config as cfg
import coupled_physics as cp
import simulator as sim
import fiber_3d as f3
import advanced_analysis as aa

st.set_page_config(page_title="Optical Fibre Digital Twin", layout="wide",
                   page_icon=":material/settings_input_antenna:",
                   initial_sidebar_state="expanded")

PLOTLY_CONFIG = {
    "displaylogo": False,
    "displayModeBar": True,
    "responsive": True,
}


def show_chart(fig, **kwargs):
    """Render a Plotly figure with the shared professional styling and modebar config."""
    kwargs.setdefault("width", "stretch")
    kwargs.setdefault("theme", None)
    kwargs.setdefault("config", PLOTLY_CONFIG)
    return st.plotly_chart(f3.style_figure(fig), **kwargs)

# --------------------------------------------------------------------------------------
# Cached computations
# --------------------------------------------------------------------------------------
def _sig(st: cfg.SystemState) -> tuple:
    return tuple(sorted(st.__dict__.items()))


@st.cache_data(show_spinner=False, max_entries=64)
def get_physics(sig: tuple) -> cp.PhysicsResult:
    st = cfg.SystemState(**dict(sig))
    return cp.evaluate(st)


@st.cache_data(show_spinner=False, max_entries=8)
def get_sim(sig: tuple) -> sim.SimResult:
    st = cfg.SystemState(**dict(sig))
    p = cp.evaluate(st)
    return sim.run_link(st, p, with_ffe=True)


@st.cache_data(show_spinner=False, max_entries=8)
def get_ber_curve(sig: tuple) -> dict:
    st = cfg.SystemState(**dict(sig))
    p = cp.evaluate(st)
    return sim.ber_curve(st, p, mc_bits=60_000)


@st.cache_data(show_spinner=False, max_entries=4)
def get_map(sig: tuple) -> dict:
    st = cfg.SystemState(**dict(sig))
    return aa.design_space_map(st, n_L=14, n_Rb=14)


@st.cache_data(show_spinner=False, max_entries=4)
def get_yield(sig: tuple, n_runs: int) -> dict:
    st = cfg.SystemState(**dict(sig))
    return aa.monte_carlo_yield(st, n_runs=n_runs)


@st.cache_data(show_spinner=False, max_entries=4)
def get_upgrades(sig: tuple) -> dict:
    st = cfg.SystemState(**dict(sig))
    return aa.task9_upgrades(st)


@st.cache_data(show_spinner=False, max_entries=8)
def get_comparison_rows(sig: tuple) -> list[dict]:
    st = cfg.SystemState(**dict(sig))
    return aa.comparison_table(st, with_ber_curve=False)


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
def build_sidebar() -> cfg.SystemState:
    st.sidebar.title("Digital twin controls")
    st.sidebar.caption("Every control is physically coupled: nothing here is a display-only "
                       "slider.")

    with st.sidebar.expander("Quick demo presets", expanded=True, icon=":material/bolt:"):
        preset = st.selectbox("Defence presets", ["(custom)"] + list(cfg.PRESETS))
        if preset != "(custom)":
            st.session_state["state"] = cfg.preset_state(preset)
        design_choice = st.radio("Design", ["B - VCSEL (selected)", "A - LED"],
                                 index=0, horizontal=True)
        st.caption("Presets overwrite the whole state; the controls below then fine-tune it.")

    st0 = st.session_state.get("state", cfg.default_state("B"))
    if design_choice.startswith("A") and st0.design != "A":
        st0 = cfg.default_state("A")
    elif design_choice.startswith("B") and st0.design != "B":
        st0 = cfg.default_state("B")
    d = cfg.get_design(st0.design)

    with st.sidebar.expander("System and source", expanded=True, icon=":material/memory:"):
        Rb = st.slider("Data rate R_b (Mb/s)", 10.0, 1000.0, float(st0.Rb_Mbps), 5.0)
        I_drive = st.slider("Drive / bias current (mA)", 1.0, 100.0, float(st0.I_drive_mA), 0.5,
                            help="VCSEL: bias I0. LED: peak drive current.")
        mod = st.slider("Modulation depth (I1 = I0 (1+m))", 0.2, 20.0, float(st0.mod_depth), 0.1)
        age = st.slider("Operating age (years)", 0.0, 15.0, float(st0.age_years), 0.5)
        R_th = st.slider("Thermal resistance R_th (C/W)", 50.0, 1500.0,
                         float(st0.R_th_C_per_W or d.source.R_th_C_per_W), 10.0)

    with st.sidebar.expander("3D cable and mechanical faults", expanded=False,
                             icon=":material/cable:"):
        L = st.slider("Fibre length L (km)", 0.1, 5.0, float(st0.L_km), 0.05)
        R_bend = st.slider("Macrobend radius R_bend (mm)", 1.0, 60.0, float(st0.R_bend_mm), 0.5)
        N_turns = st.slider("Bend loops N_turns", 0, 10, int(st0.N_turns))
        z_bend = st.slider("Bend position z_bend (m)", 0.0, float(L * 1000), float(st0.z_bend_m),
                           10.0)
        n_splices = st.slider("Number of splices", 0, 8, int(st0.n_splices))
        dx = st.slider("Splice lateral offset (um)", 0.0, 15.0, float(st0.splice_dx_um), 0.5)
        dtheta = st.slider("Splice angular tilt (deg)", 0.0, 5.0, float(st0.splice_dtheta_deg), 0.1)
        gap = st.slider("Splice air gap (um)", 0.0, 50.0, float(st0.splice_gap_um), 1.0)
        gel = st.checkbox("Index-matching gel", value=bool(st0.index_gel))
        n_conn = st.slider("Connector pairs", 0, 6, int(st0.n_connectors))
        conn_tol = st.slider("Connector mating tolerance (0-1)", 0.0, 1.0,
                             float(st0.conn_tolerance), 0.05)
        contam = st.slider("Connector contamination (dB/pair)", 0.0, 3.0,
                           float(st0.conn_contam_dB), 0.1)
        fault = st.selectbox("Fiber fault mode", ["healthy", "crack", "cut"],
                             index=["healthy", "crack", "cut"].index(st0.fault_mode))
        z_cut = st.slider("Fault position z_cut (m)", 0.0, float(L * 1000), float(st0.z_cut_m), 10.0)
        crack = st.slider("Partial crack loss (dB)", 1.0, 30.0, float(st0.crack_loss_dB), 0.5)

    with st.sidebar.expander("Environment and receiver", expanded=False,
                             icon=":material/thermostat:"):
        T_amb = st.slider("Ambient temperature (C)", -10.0, 85.0, float(st0.T_amb_C), 1.0)
        V_rev = st.slider("PIN reverse bias V_rev (V)", 0.0, 20.0, float(st0.V_rev_V), 0.5)
        Rf = st.slider("TIA gain R_f (kohm)", 1.0, 50.0, float(st0.Rf_kohm), 0.1)
        B_TIA = st.slider("TIA bandwidth B_TIA (MHz)", 50.0, 800.0, float(st0.B_TIA_MHz), 5.0)
        amb = st.slider("Ambient light leakage (uW)", 0.0, 20.0, float(st0.ambient_light_uW), 0.5)
        emi = st.slider("EMI / shielding index (0 = perfect)", 0.0, 1.0, float(st0.emi_index), 0.05)
        ffe = st.checkbox("Task 9 FFE equaliser (5-tap MMSE)", value=bool(st0.ffe_taps))

    state = cfg.SystemState(
        design=d.key, Rb_Mbps=Rb, I_drive_mA=I_drive, mod_depth=mod, age_years=age,
        R_th_C_per_W=R_th, L_km=L, R_bend_mm=R_bend, N_turns=N_turns, z_bend_m=z_bend,
        n_splices=n_splices, splice_dx_um=dx, splice_dtheta_deg=dtheta, splice_gap_um=gap,
        index_gel=gel, n_connectors=n_conn, conn_tolerance=conn_tol, conn_contam_dB=contam,
        fault_mode=fault, z_cut_m=z_cut, crack_loss_dB=crack, T_amb_C=T_amb, V_rev_V=V_rev,
        Rf_kohm=Rf, B_TIA_MHz=B_TIA, ambient_light_uW=amb, emi_index=emi,
        ffe_taps=5 if ffe else 0,
    )
    st.session_state["state"] = state
    return state


# --------------------------------------------------------------------------------------
# KPI strip
# --------------------------------------------------------------------------------------
def kpi_strip(p: cp.PhysicsResult, r: sim.SimResult, cur: dict) -> None:
    badge = {
        "PASS": ("green", ":material/check_circle:"),
        "DEGRADED": ("orange", ":material/warning:"),
    }.get(p.link_status, ("red", ":material/error:"))
    cols = st.columns(8)
    items = [
        ("Received power", f"{p.P_rx_dBm:.2f} dBm", f"avg basis, L = {p.L_total_dB:.2f} dB"),
        ("Power margin", f"{p.margin_design_dB:.1f} dB", f"design basis, S = -32.0 dBm"),
        ("Junction temp", f"{p.T_junction_C:.1f} C", f"lambda = {p.lambda_nm:.2f} nm"),
        ("System bandwidth", f"{p.B_sys_Hz/1e6:.0f} MHz", f"t_r = {p.t_r_sys_s*1e9:.2f} ns"),
        ("Q-factor", f"{r.eye['q']:.1f}", "eye Q, ISI included"),
        ("Simulated BER", f"{r.ber_semi:.1e}", f"MC {r.ber_mc:.1e}"),
        ("Sensitivity", f"{cur.get('sens_semi_dBm', float('nan')):.1f} dBm", "ISI aware, 1e-9"),
    ]
    for c, (label, value, sub) in zip(cols, items):
        with c:
            st.metric(label, value, help=sub, border=True)
    with cols[-1]:
        with st.container(border=True):
            st.caption("Link status")
            st.badge(p.link_status, color=badge[0], icon=badge[1])
            st.caption(p.status_reason)
    if p.warnings:
        for w in p.warnings:
            st.warning(w, icon=":material/warning:")
    else:
        st.success("No engineering warnings: bend radius above the mechanical minimum, "
                   "TIA inside its swing, bias above threshold.",
                   icon=":material/check_circle:")


# --------------------------------------------------------------------------------------
# Tabs
# --------------------------------------------------------------------------------------
def tab_cable(state: cfg.SystemState, p: cp.PhysicsResult) -> None:
    c1, c2 = st.columns([1.35, 1])
    with c1:
        show_chart(f3.figure_link_3d(state, p), width="stretch",
                        theme=None, config=PLOTLY_CONFIG)
    with c2:
        show_chart(f3.figure_ray_leak(state, p), width="stretch",
                        theme=None, config=PLOTLY_CONFIG)
        st.caption("Geometry alone frees only rays within a/R_bend of the critical angle; "
                   "the rest of the measured bend loss is tunnelling of the evanescent tail, "
                   "which the coupled loss model integrates.")
    c3, c4 = st.columns([1.35, 1])
    with c3:
        show_chart(
            f3.figure_otdr(state, p, compare=st.checkbox(
                "Compare healthy / bend / splice / cut", value=False)),
            width="stretch", theme=None, config=PLOTLY_CONFIG,
        )
    with c4:
        show_chart(f3.figure_loss_waterfall(state, p), width="stretch",
                        theme=None, config=PLOTLY_CONFIG)
    with st.expander("Loss budget table", icon=":material/table_chart:"):
        rows = [dict(Term=k, Loss_dB=round(v, 3)) for k, v in p.loss_breakdown.items()]
        rows.append(dict(Term="TOTAL", Loss_dB=round(p.L_total_dB, 3)))
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def tab_scope(state: cfg.SystemState, p: cp.PhysicsResult, r: sim.SimResult) -> None:
    n_show = min(40 * r.sps, r.bits.size * r.sps)
    t = r.t_s[:n_show] * 1e9
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Optical power launched and received**")
        st.line_chart(pd.DataFrame({"P_tx (mW)": r.p_tx_W[:n_show] * 1e3,
                                    "P_rx (uW)": r.p_rx_W[:n_show] * 1e6}, index=t),
                      height=240)
    with c2:
        st.markdown("**TIA output with the decision threshold**")
        st.line_chart(pd.DataFrame({"noiseless (mV)": r.v_out_V[:n_show] * 1e3,
                                    "with noise (mV)": r.v_noisy_V[:n_show] * 1e3,
                                    "threshold (mV)": np.full(n_show, r.threshold_A * 1e3)},
                                   index=t), height=240)

    c3, c4 = st.columns([1.3, 1])
    with c3:
        sps = r.sps
        seg = 2 * sps
        wave = np.roll(r.v_noisy_V * 1e3, -((r.phase_samples + sps // 2) % sps))
        n_seg = wave.size // seg - 1
        traces = np.stack([wave[k * seg:(k + 1) * seg] for k in range(n_seg)])
        st.markdown("**Persistence eye diagram**")
        st.scatter_chart(pd.DataFrame({"t (UI)": np.tile(np.arange(seg) / sps, n_seg),
                                       "v (mV)": traces.ravel()}).sample(
            n=min(6000, traces.size), random_state=0),
            x="t (UI)", y="v (mV)", height=320)
        st.caption(f"eye height {r.eye['height_mV']:.1f} mV, width {r.eye['width_ui']:.2f} UI, "
                   f"DJ {r.eye['dj_ui']*1e3:.1f} mUI, RJ {r.eye['rj_ui']*1e3:.1f} mUI")
    with c4:
        st.markdown("**Coupled variables, live**")
        table = [
            ("Junction temperature", f"{p.T_junction_C:.2f} C", "T_amb + R_th P_diss"),
            ("Peak wavelength", f"{p.lambda_nm:.2f} nm", f"drift {p.dlam_dT_nm_per_C:.2f} nm/C"),
            ("Mark / space power", f"{p.P_mark_dBm:.2f} / {cp.dbm(p.P0_W):.2f} dBm",
             "derived from Pt_avg and ER"),
            ("Extinction ratio", f"{p.ER_dB:.2f} dB", f"linear {p.ER_linear:.2f}"),
            ("Source bandwidth", f"{p.B_T_Hz/1e6:.1f} MHz", f"t_r {p.t_r_TX_s*1e9:.2f} ns"),
            ("Fibre attenuation", f"{p.alpha_dB_per_km:.3f} dB/km", "Rayleigh + baseline"),
            ("Macrobend loss", f"{p.L_bend_dB:.3f} dB", f"Rc {cfg.get_design(state.design).fiber.R_critical_mm:.2f} mm"),
            ("Splice loss each", f"{p.L_splice_each_dB:.3f} dB", "geometry + Fresnel"),
            ("Connector loss each", f"{p.L_conn_each_dB:.3f} dB", "mating + contamination"),
            ("Dispersion (modal/chrom)", f"{p.t_modal_s*1e9:.2f} / {p.t_chrom_s*1e9:.2f} ns", ""),
            ("Fibre / system bandwidth", f"{p.B_F_Hz/1e6:.0f} / {p.B_sys_Hz/1e6:.0f} MHz", ""),
            ("PIN capacitance", f"{p.C_junction_F*1e12:.2f} pF", f"at V_rev {state.V_rev_V:.1f} V"),
            ("Noise sigma (mark/space)", f"{p.sigma_mark_A*1e9:.1f} / {p.sigma_space_A*1e9:.1f} nA",
             p.noise.dominant()),
            ("Optimal / midpoint threshold", f"{p.I_threshold_opt_A*1e6:.2f} / "
                                             f"{p.I_threshold_mid_A*1e6:.2f} uA", ""),
            ("Q / BER (analytic)", f"{p.Q_factor:.1f} / {p.BER:.1e}", ""),
            ("TIA swing / limit", f"{p.saturation_Vpp:.2f} Vpp", f"overload {p.overload_V:.2f} V"),
        ]
        st.dataframe(pd.DataFrame(table, columns=["Variable", "Value", "Origin"]),
                     width="stretch", hide_index=True, height=430)


def tab_noise(state: cfg.SystemState, p: cp.PhysicsResult, cur: dict) -> None:
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig = f3_lossless_ber(cur, p)
        show_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
    with c2:
        comps = {"shot mark": p.noise.shot_mark, "shot space": p.noise.shot_space,
                 "dark": p.noise.dark, "thermal": p.noise.thermal, "TIA enC": p.noise.tia,
                 "RIN": p.noise.rin_mark, "ambient": p.noise.ambient, "EMI": p.noise.emi}
        st.markdown("**Input-referred noise breakdown (nA RMS)**")
        st.bar_chart(pd.DataFrame({"nA": {k: v * 1e9 for k, v in comps.items()}}), height=260)
        st.caption(f"dominant source: {p.noise.dominant()} - in a TIA receiver the amplifier "
                   f"voltage noise acting on the input capacitance usually wins")

    temps = np.arange(-10, 86, 5)
    sens = [get_physics(_sig(state.copy(T_amb_C=float(T)))).sensitivity_dBm for T in temps]
    marg = [get_physics(_sig(state.copy(T_amb_C=float(T)))).margin_design_dB for T in temps]
    st.markdown("**Sensitivity and margin versus ambient temperature**")
    st.line_chart(pd.DataFrame({"sensitivity (dBm)": sens, "margin (dB)": marg},
                               index=[f"{T:.0f} C" for T in temps]), height=260)

    ages = np.arange(0, 15.5, 1.5)
    m_age = [get_physics(_sig(state.copy(age_years=float(a)))).margin_design_dB for a in ages]
    st.markdown("**Margin versus operating age**")
    st.line_chart(pd.DataFrame({"margin (dB)": m_age},
                               index=[f"{a:.1f} yr" for a in ages]), height=220)


def f3_lossless_ber(cur: dict, p: cp.PhysicsResult):
    """Plotly BER waterfall built from the cached curve."""
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=cur["p_dBm"], y=cur["theory"], name="closed-form theory",
                             line=dict(color="#c9d1d9", dash="dash")))
    fig.add_trace(go.Scatter(x=cur["p_dBm"], y=cur["semi"], name="semi-analytical (ISI aware)",
                             line=dict(color="#58a6ff")))
    ok = np.isfinite(cur["mc"]) & (cur["mc"] > 0)
    if ok.any():
        fig.add_trace(go.Scatter(x=cur["p_dBm"][ok], y=cur["mc"][ok], mode="markers",
                                 name="Monte-Carlo", marker=dict(color="#ff7b72", size=6)))
    fig.add_hline(y=1e-9, line=dict(color="#ff7b72", dash="dot"),
                  annotation_text="target 1e-9", annotation_position="top left")
    fig.add_vline(x=p.P_rx_dBm, line=dict(color="#3fb950", dash="dashdot"),
                  annotation_text=f"operating {p.P_rx_dBm:.1f} dBm",
                  annotation_position="bottom left")
    fig.update_yaxes(type="log", title="BER", range=[-16, 0])
    fig.update_xaxes(title="Average received power (dBm)")
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b0f14",
        plot_bgcolor="#0b0f14",
        height=460,
        margin=dict(l=64, r=24, t=100, b=95),
        title=dict(
            text=(f"BER waterfall<br>"
                  f"<sub>ISI penalty {cur['isi_penalty_dB']:.2f} dB | "
                  f"sensitivity {cur['sens_semi_dBm']:.2f} dBm</sub>"),
            x=0.0,
            xanchor="left",
            y=1.0,
            yref="paper",
            yanchor="bottom",
            pad=dict(b=14),
            font=dict(size=13),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


def tab_design_space(state: cfg.SystemState, p: cp.PhysicsResult) -> None:
    import plotly.graph_objects as go
    both = cp.evaluate_both(state)
    c1, c2 = st.columns([1, 1])
    with c1:
        rows = []
        for key in ("A", "B"):
            q = both[key]
            rows.append(dict(Design=key, Source=cfg.get_design(key).source.part,
                             Pt_avg_dBm=round(q.P_avg_dBm, 2), Pr_dBm=round(q.P_rx_dBm, 2),
                             Sens_dBm=round(q.sensitivity_dBm, 2),
                             Margin_dB=round(q.margin_design_dB, 2),
                             ER_dB=round(q.ER_dB, 2),
                             Bsys_MHz=round(q.B_sys_Hz / 1e6, 1),
                             tr_ns=round(q.t_r_sys_s * 1e9, 2),
                             chrom_ns=round(q.t_chrom_s * 1e9, 2),
                             modal_ns=round(q.t_modal_s * 1e9, 2)))
        st.markdown("**Design A against Design B under the same conditions**")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        fig = go.Figure()
        for key, colour in (("A", "#e07b00"), ("B", "#1f6feb")):
            c = get_ber_curve(_sig(state.copy(design=key,
                                           I_drive_mA=cfg.get_design(key).source.I_bias_default_mA,
                                           mod_depth=cfg.get_design(key).source.mod_depth_default,
                                           R_th_C_per_W=cfg.get_design(key).source.R_th_C_per_W)))
            fig.add_trace(go.Scatter(x=c["p_dBm"], y=c["semi"], name=f"Design {key}",
                                     line=dict(color=colour)))
        fig.add_hline(y=1e-9, line=dict(color="#ff7b72", dash="dot"),
                      annotation_text="target 1e-9", annotation_position="top left")
        fig.update_yaxes(type="log", title="BER", range=[-16, 0])
        fig.update_xaxes(title="Average received power (dBm)")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0b0f14",
            height=390,
            margin=dict(l=64, r=24, t=90, b=88),
            title=dict(
                text="BER comparison: Design A (LED) vs Design B (VCSEL)",
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.22,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=11),
            ),
        )
        show_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
    with c2:
        mp = get_map(_sig(state))
        fig = go.Figure()
        for key, colour in (("A", "#e07b00"), ("B", "#1f6feb")):
            dd = mp["designs"][key]
            fig.add_trace(go.Contour(
                x=mp["L_km"], y=mp["Rb_Mbps"], z=dd["margin_dB"],
                colorscale="Viridis", showscale=(key == "B"),
                colorbar=dict(
                    title=dict(text="Margin (dB)", side="right"),
                    thickness=14,
                    len=0.72,
                    y=0.45,
                    yanchor="middle",
                    x=1.02,
                    xanchor="left",
                ),
                contours=dict(showlabels=True),
                name=f"Design {key} margin (dB)", opacity=0.85,
            ))
            fig.add_trace(go.Scatter(x=dd["reach_att_km"], y=mp["Rb_Mbps"], mode="lines",
                                     name=f"{key} attenuation limit",
                                     line=dict(color=colour, width=3)))
            fig.add_trace(go.Scatter(x=dd["reach_disp_km"], y=mp["Rb_Mbps"], mode="lines",
                                     name=f"{key} dispersion limit",
                                     line=dict(color=colour, width=2, dash="dot")))
        fig.add_trace(go.Scatter(x=[1.0], y=[100.0], mode="markers", name="operating point",
                                 marker=dict(size=15, color="#ffd166", symbol="star",
                                             line=dict(color="black", width=1))))
        fig.update_yaxes(type="log", title="Bit rate (Mb/s)")
        fig.update_xaxes(title="Fibre length (km)")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0b0f14",
            height=500,
            margin=dict(l=64, r=82, t=95, b=130),
            title=dict(
                text="Reach vs bit rate: attenuation and dispersion limits",
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.18,
                xanchor="center",
                x=0.5,
                bgcolor="rgba(0,0,0,0)",
                font=dict(size=10),
            ),
        )
        show_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def tab_yield(state: cfg.SystemState, p: cp.PhysicsResult) -> None:
    import plotly.graph_objects as go
    c1, c2 = st.columns([1, 1])
    with c1:
        n_runs = st.select_slider("Monte Carlo runs", options=[200, 500, 1000, 2000], value=1000)
        mc = get_yield(_sig(state), int(n_runs))
        fig = go.Figure(go.Histogram(x=mc["margins_dB"], nbinsx=45, marker_color="#1f6feb"))
        fig.add_vline(x=0.0, line=dict(color="#ff7b72", width=2),
                      annotation_text="0 dB failure", annotation_position="top right")
        fig.add_vline(x=mc["p5_dB"], line=dict(color="#d2a8ff", dash="dash"),
                      annotation_text=f"5th pct {mc['p5_dB']:.2f} dB",
                      annotation_position="top left")
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0b0f14",
            height=410,
            margin=dict(l=60, r=24, t=100, b=60),
            title=dict(
                text=(f"Monte Carlo margin ({n_runs} runs)<br>"
                      f"<sub>yield {mc['yield_pct']:.1f}% | "
                      f"degraded {mc['degraded_pct']:.1f}% | "
                      f"worst {mc['worst_dB']:.2f} dB</sub>"),
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            xaxis_title="Power margin (dB)",
            yaxis_title="Runs",
        )
        show_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)
        st.caption("Samples source slope, connector mating, splice geometry, bend radius, "
                   "ambient 0-70 C, ageing 0-10 yr, Rf and responsivity.")
    with c2:
        up = get_upgrades(_sig(state))
        df = pd.DataFrame([{"Case": r["label"],
                            "Sens (dBm)": round(r["sensitivity_dBm"], 2),
                            "Margin (dB)": round(r["margin_dB"], 2),
                            "Gain (dB)": round(r["margin_gain_dB"], 2),
                            "FFE (dB)": round(r["ffe_gain_dB"], 2),
                            "Sat (Vpp)": round(r["saturation_Vpp"], 2)}
                           for r in up["rows"]])
        st.markdown("**Task 9 upgrade comparator**")
        st.dataframe(df, width="stretch", hide_index=True, height=250)
        max_gain = max(float(df["Gain (dB)"].max()), 0.5)
        min_gain = min(float(df["Gain (dB)"].min()), 0.0)
        fig = go.Figure(go.Bar(
            x=df["Case"],
            y=df["Gain (dB)"],
            marker_color="#3fb950",
            text=[f"{v:+.2f} dB" for v in df["Gain (dB)"]],
            textposition="outside",
            cliponaxis=False,
        ))
        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0b0f14",
            plot_bgcolor="#0b0f14",
            height=370,
            margin=dict(l=60, r=24, t=90, b=95),
            title=dict(
                text="Task 9 margin gain versus baseline",
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            yaxis=dict(title="Margin gain (dB)", range=[min_gain * 1.15, max_gain * 1.25]),
            xaxis=dict(tickangle=-20, tickfont=dict(size=10), automargin=True),
        )
        show_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)

    st.markdown("**Export the report tables**")
    rows = get_comparison_rows(_sig(state))
    df = pd.DataFrame(rows)
    c3, c4 = st.columns(2)
    with c3:
        st.download_button("Download comparison_table.csv", df.to_csv(index=False),
                           file_name="comparison_table.csv", mime="text/csv",
                           icon=":material/download:")
    with c4:
        st.download_button("Download comparison_table.md", df.to_markdown(index=False),
                           file_name="comparison_table.md", mime="text/markdown",
                           icon=":material/download:")
    st.dataframe(df, width="stretch", hide_index=True, height=320)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    st.title("Optical fibre digital twin")
    st.caption("3D interactive physical-layer simulator | 100 Mb/s NRZ-OOK over 1 km OM3 at "
               "850 nm | Design A (LED, HFBR-1414Z) vs Design B (VCSEL, OPV314AT) | PIN + TIA "
               "receiver | target BER 1e-9")

    st0 = build_sidebar()
    p = get_physics(_sig(st0))
    r = get_sim(_sig(st0))
    cur = get_ber_curve(_sig(st0))
    kpi_strip(p, r, cur)

    tabs = st.tabs([":material/view_in_ar: 3D cable & fault lab",
                    ":material/monitor_heart: Optical oscilloscope",
                    ":material/graphic_eq: Noise, BER & thermal",
                    ":material/insights: Design space & LED vs laser",
                    ":material/fact_check: Yield, Task 9 & export"])
    with tabs[0]:
        tab_cable(st0, p)
    with tabs[1]:
        tab_scope(st0, p, r)
    with tabs[2]:
        tab_noise(st0, p, cur)
    with tabs[3]:
        tab_design_space(st0, p)
    with tabs[4]:
        tab_yield(st0, p)

    with st.expander("Parameter table and locked conventions", icon=":material/menu_book:"):
        st.markdown(cfg.parameter_table_markdown())
        st.markdown("**Power convention.** Average NRZ-OOK power is the primary anchor, "
                    "half the datasheet mark figure. The mark and space levels are derived "
                    "from that average and the linear extinction ratio, "
                    "P1 = 2r/(r+1) Pt_avg and P0 = 2/(r+1) Pt_avg, so the average never "
                    "drifts and the extinction ratio is charged once.")
    st.caption(f"Engine: {p.design_label} | total loss {p.L_total_dB:.2f} dB | "
               f"Pr {p.P_rx_dBm:.2f} dBm | design margin {p.margin_design_dB:.2f} dB | "
               f"{p.link_status}")


if __name__ == "__main__":
    main()
