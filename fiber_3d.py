"""
fiber_3d.py
===========
Interactive 3D fibre route, bend/splice/cut geometry, ray-leakage visualiser and OTDR.

Three models, all built with :mod:`plotly.graph_objects` so they rotate, zoom and hover
inside Streamlit:

Model 1  ``figure_link_3d``    - the whole cable as a colour-mapped 3D tube from the
                                 transmitter box, through connector 1, the macrobend coil
                                 (whose radius and turn count follow the sliders), the
                                 splice sleeves at their real positions, any cut or crack,
                                 connector 2 and the receiver box. Colour is the live
                                 optical power P(z); hover gives distance, power, cumulative
                                 loss and the local event.
Model 2  ``figure_ray_leak``   - core and cladding as transparent cylinders bent at the live
                                 radius, with traced rays. Rays whose incidence angle
                                 exceeds the critical angle leave the core into the
                                 cladding, which is the physical origin of macrobending
                                 loss.
Model 3  ``figure_otdr``       - simulated OTDR trace: round-trip slope, step losses,
                                 Fresnel spikes at connectors and at a break, noise floor
                                 past a cut.

Every geometry is driven by :class:`coupled_physics.PhysicsResult`, so the picture and the
numbers can never disagree.
"""

from __future__ import annotations

import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import config as cfg
import coupled_physics as cp

# --------------------------------------------------------------------------------------
# Look and feel
# --------------------------------------------------------------------------------------
# Shared palette - matches .streamlit/config.toml so charts sit flush on the app surfaces
PAPER_BG = "#0F1828"
PLOT_BG = "#0F1828"
GRID = "#1C2840"
AXIS_LINE = "#2B3A55"
FONT_COLOR = "#CBD5E1"
TITLE_COLOR = "#F1F5F9"
FONT_FAMILY = "Inter, 'Segoe UI', Roboto, Arial, sans-serif"
_3D_TYPES = {"mesh3d", "scatter3d", "surface", "cone", "volume", "isosurface"}


def style_figure(fig: go.Figure) -> go.Figure:
    """Apply the dashboard's professional look to any Plotly figure (2D or 3D)."""
    fig.update_layout(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(family=FONT_FAMILY, color=FONT_COLOR, size=12),
        title_font=dict(family=FONT_FAMILY, color=TITLE_COLOR, size=14),
        hoverlabel=dict(bgcolor="#16223A", bordercolor=AXIS_LINE,
                        font=dict(family=FONT_FAMILY, color=TITLE_COLOR, size=12)),
        legend=dict(font=dict(color=FONT_COLOR)),
    )
    if any(getattr(t, "type", "") not in _3D_TYPES for t in fig.data):
        axis = dict(gridcolor=GRID, zerolinecolor=AXIS_LINE, linecolor=AXIS_LINE,
                    showline=True, ticks="outside", tickcolor=AXIS_LINE,
                    title_font=dict(color=FONT_COLOR))
        fig.update_xaxes(**axis)
        fig.update_yaxes(**axis)
    return fig


POWER_COLORSCALE = [
    [0.00, "#3b0000"], [0.20, "#8b0000"], [0.40, "#d94801"],
    [0.60, "#f0a202"], [0.80, "#a6d608"], [1.00, "#39ff88"],
]
LAYOUT_3D = dict(
    template="plotly_dark",
    paper_bgcolor=PAPER_BG,
    scene=dict(
        bgcolor=PAPER_BG,
        xaxis=dict(title="Distance along link (display units)", gridcolor=GRID,
                   showbackground=False),
        yaxis=dict(title="", gridcolor=GRID, showbackground=False),
        zaxis=dict(title="", gridcolor=GRID, showbackground=False),
        camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9)),
        aspectmode="data",
    ),
    margin=dict(l=12, r=90, t=105, b=85),
    font=dict(family=FONT_FAMILY, size=12),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.04,
        xanchor="center",
        x=0.5,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=10),
    ),
)
LAYOUT_2D = dict(
    template="plotly_dark",
    paper_bgcolor=PAPER_BG,
    plot_bgcolor=PAPER_BG,
    font=dict(family=FONT_FAMILY, size=12),
    margin=dict(l=64, r=28, t=95, b=95),
    legend=dict(
        orientation="h",
        yanchor="top",
        y=-0.22,
        xanchor="center",
        x=0.5,
        bgcolor="rgba(0,0,0,0)",
        font=dict(size=10),
    ),
)

DISPLAY_LENGTH = 10.0      # display units for the whole link


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------
def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 0 else np.array([1.0, 0.0, 0.0])


def _frame(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit vectors perpendicular to the tangent."""
    ref = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(ref, tangent))) > 0.95:
        ref = np.array([0.0, 1.0, 0.0])
    n1 = _unit(np.cross(tangent, ref))
    n2 = _unit(np.cross(tangent, n1))
    return n1, n2


def _tube_mesh(pts: np.ndarray, values: np.ndarray, labels: list[str], radius: float = 0.06,
               n_ring: int = 8, colorscale=POWER_COLORSCALE, cmin: float | None = None,
               cmax: float | None = None, name: str = "fibre", opacity: float = 1.0) -> go.Mesh3d:
    """A colour-mapped tube around a 3D polyline, with per-vertex hover text."""
    n = len(pts)
    xs, ys, zs, inten, text = [], [], [], [], []
    for i in range(n):
        if i == 0:
            tan = _unit(pts[1] - pts[0])
        elif i == n - 1:
            tan = _unit(pts[-1] - pts[-2])
        else:
            tan = _unit(pts[i + 1] - pts[i - 1])
        n1, n2 = _frame(tan)
        for k in range(n_ring):
            a = 2.0 * math.pi * k / n_ring
            p = pts[i] + radius * (math.cos(a) * n1 + math.sin(a) * n2)
            xs.append(float(p[0]))
            ys.append(float(p[1]))
            zs.append(float(p[2]))
            inten.append(float(values[i]))
            text.append(labels[i])
    ii, jj, kk = [], [], []
    for i in range(n - 1):
        for k in range(n_ring):
            a = i * n_ring + k
            b = i * n_ring + (k + 1) % n_ring
            c = (i + 1) * n_ring + k
            d = (i + 1) * n_ring + (k + 1) % n_ring
            ii += [a, b]
            jj += [b, d]
            kk += [c, c]
    return go.Mesh3d(
        x=xs, y=ys, z=zs, i=ii, j=jj, k=kk, intensity=inten, colorscale=colorscale,
        cmin=float(np.min(values)) if cmin is None else cmin,
        cmax=float(np.max(values)) if cmax is None else cmax,
        opacity=opacity, flatshading=False, name=name,
        colorbar=dict(
            title=dict(text="P (dBm)", side="right"),
            thickness=14,
            len=0.70,
            y=0.45,
            yanchor="middle",
            x=1.02,
            xanchor="left",
        ),
        hovertext=text, hoverinfo="text",
    )


def _cuboid(center, size, color: str, name: str, opacity: float = 1.0) -> go.Mesh3d:
    cx, cy, cz = center
    sx, sy, sz = size
    xs = [cx - sx / 2, cx + sx / 2, cx + sx / 2, cx - sx / 2] * 2
    ys = [cy - sy / 2] * 4 + [cy + sy / 2] * 4
    zs = [cz - sz / 2, cz - sz / 2, cz + sz / 2, cz + sz / 2,
          cz - sz / 2, cz - sz / 2, cz + sz / 2, cz + sz / 2]
    ii = [0, 0, 4, 4, 0, 0, 1, 1, 2, 2, 3, 3]
    jj = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 0, 4]
    kk = [2, 3, 6, 7, 5, 4, 6, 2, 7, 3, 4, 0]
    return go.Mesh3d(x=xs, y=ys, z=zs, i=ii, j=jj, k=kk, color=color, opacity=opacity,
                     name=name, hoverinfo="name", flatshading=True)


def _sphere(center, radius, color, name, opacity=0.9) -> go.Mesh3d:
    u = np.linspace(0, 2 * np.pi, 18)
    v = np.linspace(0, np.pi, 12)
    xs = center[0] + radius * np.outer(np.cos(u), np.sin(v)).ravel()
    ys = center[1] + radius * np.outer(np.sin(u), np.sin(v)).ravel()
    zs = center[2] + radius * np.outer(np.ones_like(u), np.cos(v)).ravel()
    return go.Mesh3d(x=xs, y=ys, z=zs, color=color, opacity=opacity, name=name,
                     hoverinfo="name", alphahull=0)


def _ring(center, axis, radius, color, name) -> go.Scatter3d:
    ax = _unit(np.asarray(axis, dtype=float))
    n1, n2 = _frame(ax)
    t = np.linspace(0, 2 * np.pi, 60)
    pts = np.array(center) + radius * (np.outer(np.cos(t), n1) + np.outer(np.sin(t), n2))
    return go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
                        line=dict(color=color, width=6), name=name, hoverinfo="name")


# --------------------------------------------------------------------------------------
# Model 1 - the 3D link
# --------------------------------------------------------------------------------------
def route_path(state: cfg.SystemState, phys: cp.PhysicsResult | None = None,
               n_points: int = 900) -> dict:
    """3D polyline of the cable plus the power, cumulative loss and event label per point."""
    if phys is None:
        phys = cp.evaluate(state)
    prof = cp.power_profile(state, cfg.get_design(state.design), phys, n_points=n_points)
    L = float(state.L_km) * 1000.0
    z = prof["z"]
    x = z / L * DISPLAY_LENGTH
    y = np.zeros_like(z)
    zz = np.zeros_like(z)

    # macrobend coil: amplitude and turn count follow the sliders
    if int(state.N_turns) > 0 and state.R_bend_mm > 0:
        R_disp = 0.22 + 0.60 * min(float(state.R_bend_mm) / 30.0, 1.6)
        w = min(max(0.06 * L, 4.0), 0.10 * L)
        zb = float(np.clip(state.z_bend_m, w / 2, L - w / 2))
        mask = (z >= zb - w / 2) & (z <= zb + w / 2)
        t = (z[mask] - (zb - w / 2)) / w
        amp = R_disp * np.sin(np.pi * t)
        phase = 2.0 * np.pi * int(state.N_turns) * t
        y[mask] = amp * np.cos(phase)
        zz[mask] = amp * np.sin(phase)

    labels = []
    for zi, pi, ci, ei in zip(z, prof["power_dBm"], prof["cumulative_loss_dB"],
                              prof["event_label"]):
        labels.append(f"z = {zi:7.1f} m<br>P = {pi:7.2f} dBm<br>"
                      f"cumulative loss = {ci:5.2f} dB<br>event: {ei}")

    # a full cut physically breaks the tube
    if state.fault_mode == "cut":
        z_cut = float(np.clip(state.z_cut_m, 0.0, L))
        gap = max(L / 400.0, 1.0)
        keep = (z < z_cut - gap) | (z > z_cut + gap)
        return dict(x=x[keep], y=y[keep], z=zz[keep], s=z[keep],
                    power=prof["power_dBm"][keep], cum=prof["cumulative_loss_dB"][keep],
                    labels=[lab for lab, k in zip(labels, keep) if k],
                    events=prof["events"], profile=prof, z_cut=z_cut,
                    gap=gap, phys=phys, L=L)
    return dict(x=x, y=y, z=zz, s=z, power=prof["power_dBm"], cum=prof["cumulative_loss_dB"],
                labels=labels, events=prof["events"], profile=prof, z_cut=None, gap=0.0,
                phys=phys, L=L)


def figure_link_3d(state: cfg.SystemState, phys: cp.PhysicsResult | None = None) -> go.Figure:
    """Model 1: interactive 3D optical link, cable path, faults and power colour map."""
    if phys is None:
        phys = cp.evaluate(state)
    route = route_path(state, phys)
    d = cfg.get_design(state.design)
    L = route["L"]
    xmax = DISPLAY_LENGTH

    pts = np.column_stack([route["x"], route["y"], route["z"]])
    fig = go.Figure()
    if len(pts) > 1:
        fig.add_trace(_tube_mesh(pts, route["power"], route["labels"], radius=0.055))

    # transmitter and receiver boxes
    fig.add_trace(_cuboid((-0.45, 0.0, 0.0), (0.7, 0.7, 0.7), "#1f6feb",
                          f"Transmitter: {d.source.part}"))
    fig.add_trace(_cuboid((xmax + 0.45, 0.0, 0.0), (0.7, 0.7, 0.7), "#8250df",
                          f"Receiver: {d.receiver.pin_part} + {d.receiver.tia_part}"))

    # connector markers and splice sleeves at their real positions
    for e in route["events"]:
        xe = e["z"] / L * xmax
        if e["kind"] == "connector":
            fig.add_trace(_ring((xe, 0, 0), (1, 0, 0), 0.16, "#58a6ff",
                                f"{e['label']}: {e['loss']:.2f} dB"))
        elif e["kind"] == "splice":
            fig.add_trace(_ring((xe, 0, 0), (1, 0, 0), 0.13, "#3fb950",
                                f"{e['label']}: {e['loss']:.2f} dB"))
        elif e["kind"] == "bend":
            fig.add_trace(go.Scatter3d(x=[xe], y=[0.0], z=[0.9], mode="text",
                                       text=[f"{e['label']}<br>{e['loss']:.2f} dB"],
                                       textfont=dict(color="#f0a202", size=11),
                                       showlegend=False, hoverinfo="skip"))
        elif e["kind"] in ("cut", "crack"):
            xc = e["z"] / L * xmax
            colour = "#ff2d2d" if e["kind"] == "cut" else "#ff9e2d"
            fig.add_trace(_sphere((xc, 0.0, 0.0), 0.16, colour,
                                  f"{e['label']}: {e['loss']:.1f} dB"))
            fig.add_trace(go.Scatter3d(x=[xc, xc], y=[0, 0], z=[-0.45, 0.45], mode="lines",
                                       line=dict(color=colour, width=8),
                                       name="fault marker", hoverinfo="name"))

    # mechanical safe-bend warning marker
    safe = cfg.coupling("mechanical_safe_bend_radius")
    if float(state.R_bend_mm) < safe:
        xb = float(np.clip(state.z_bend_m, 0.0, L)) / L * xmax
        fig.add_trace(go.Scatter3d(x=[xb], y=[0.0], z=[-1.0], mode="text",
                                   text=[f"BELOW {safe:.0f} mm MECHANICAL MINIMUM"],
                                   textfont=dict(color="#ff2d2d", size=12), showlegend=False,
                                   hoverinfo="skip"))

    fig.update_layout(**LAYOUT_3D)
    fig.update_layout(
        height=490,
        title=dict(
            text=(f"{d.label} - live optical power along route<br>"
                  f"<sub>Pt {phys.P_avg_dBm:.2f} dBm | Pr {phys.P_rx_dBm:.2f} dBm | "
                  f"Loss {phys.L_total_dB:.2f} dB</sub>"),
            x=0.0,
            xanchor="left",
            y=1.0,
            yref="paper",
            yanchor="bottom",
            pad=dict(b=14),
            font=dict(size=13),
        ),
    )
    return fig


# --------------------------------------------------------------------------------------
# Model 2 - core/cladding ray leakage
# --------------------------------------------------------------------------------------
def ray_paths(state: cfg.SystemState, phys: cp.PhysicsResult | None = None,
              n_rays: int = 8, n_bounce: int = 26) -> dict:
    """Traced rays inside a bent core; rays beyond the critical angle escape.

    Geometry: the fibre axis follows a circular arc of radius R_arc (display units, scaled
    from the live bend radius). Each ray zig-zags between the core walls at its own
    propagation angle theta. At every bounce the incidence angle against the wall normal is
    theta + a/R_bend, so as R_bend falls the highest-order rays exceed the critical angle
    asin(NA/n1) and leave the core - the physical origin of macrobending loss.
    """
    if phys is None:
        phys = cp.evaluate(state)
    d = cfg.get_design(state.design)
    fib = d.fiber
    theta_c = math.asin(min(fib.NA / fib.n1, 1.0))
    a_um = fib.core_radius_um
    R_mm = max(float(state.R_bend_mm), 0.5)

    R_arc = 0.55 + 2.6 * min(R_mm / 30.0, 1.8)
    a_disp = 0.14
    clad_disp = 0.34
    span = min(2.4, 3.2 * R_arc / (R_arc + 1.0))     # angular span of the drawn arc

    def axis_point(phi: float) -> np.ndarray:
        return np.array([R_arc * math.sin(phi), R_arc * (1.0 - math.cos(phi)), 0.0])

    def normal(phi: float) -> np.ndarray:
        # points from the axis toward the centre of curvature
        return np.array([-math.sin(phi), math.cos(phi), 0.0])

    fracs = np.linspace(0.55, 1.0, n_rays)
    rays = []
    for frac in fracs:
        theta = frac * theta_c
        # geometric walk: bounce every ds of arc length
        ds = 2.0 * a_um * 1e-6 / max(math.tan(theta), 1e-9)
        u = 0.0
        sign = 1.0
        pts = []
        escaped = False
        phi = -span / 2
        phi_step = span / 90.0
        u_norm = 0.0
        while phi < span / 2:
            axis = axis_point(phi)
            nrm = normal(phi)
            pts.append(axis + u_norm * a_disp * nrm)
            # advance along the arc; one display unit of arc = one bounce interval
            u_norm += sign * (a_disp / 6.0)
            if abs(u_norm) >= 1.0:
                # bounce: check the critical angle at this wall
                incidence = theta + a_um / (R_mm * 1000.0)
                if math.sin(min(incidence, math.pi / 2)) > math.sin(theta_c):
                    escaped = True
                    break
                u_norm = math.copysign(1.0, u_norm)
                sign = -sign
            phi += phi_step
        pts = np.array(pts)
        if escaped:
            # continue straight out of the core into (and through) the cladding
            axis = axis_point(phi)
            nrm = normal(phi)
            start = axis + math.copysign(a_disp, u_norm) * nrm
            out = []
            for k in range(1, 9):
                out.append(start + nrm * math.copysign(0.09 * k, u_norm)
                           + np.array([0.02 * k, 0.0, 0.0]))
            pts = np.vstack([pts, np.array(out)])
        rays.append(dict(frac=frac, theta_deg=math.degrees(theta), pts=pts,
                         escaped=escaped,
                         incidence_deg=math.degrees(theta + a_um / (R_mm * 1000.0))))

    # core and cladding surfaces as transparent tubes along the arc
    phi_s = np.linspace(-span / 2, span / 2, 90)
    axis_s = np.array([axis_point(p) for p in phi_s])
    return dict(rays=rays, axis=axis_s, R_arc=R_arc, a_disp=a_disp,
                clad_disp=clad_disp, theta_c_deg=math.degrees(theta_c),
                R_mm=R_mm, Rc_mm=fib.R_critical_mm, span=span, phys=phys)


def figure_ray_leak(state: cfg.SystemState, phys: cp.PhysicsResult | None = None) -> go.Figure:
    """Model 2: 3D core-cladding ray visualiser with total internal reflection and leakage."""
    if phys is None:
        phys = cp.evaluate(state)
    rp = ray_paths(state, phys)
    d = cfg.get_design(state.design)
    fig = go.Figure()

    # cladding (transparent) and core (slightly less transparent)
    for radius, colour, opacity, name in (
            (rp["clad_disp"], "#58a6ff", 0.10, "cladding 125 um"),
            (rp["a_disp"], "#39d353", 0.16, "core 50 um")):
        tube = _tube_mesh(rp["axis"], np.zeros(len(rp["axis"])), [name] * len(rp["axis"]),
                          radius=radius, n_ring=14, colorscale=[[0, colour], [1, colour]],
                          cmin=-1, cmax=1, name=name, opacity=opacity)
        tube.pop("colorbar", None)
        tube.pop("intensity", None)
        fig.add_trace(tube)

    colours = ["#f0a202", "#ffd166", "#ff7b00", "#ff2d2d", "#ff5d8f", "#c77dff"]
    for i, ray in enumerate(rp["rays"]):
        pts = ray["pts"]
        fig.add_trace(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
            line=dict(color=colours[i % len(colours)], width=4),
            name=(f"ray {i + 1}: {ray['theta_deg']:.1f} deg"
                  + (" - ESCAPES" if ray["escaped"] else " - guided")),
            hovertext=(f"launch angle {ray['theta_deg']:.2f} deg<br>"
                       f"incidence at the outer wall "
                       f"{ray['incidence_deg']:.2f} deg<br>"
                       f"critical angle {rp['theta_c_deg']:.2f} deg<br>"
                       + ("escapes into the cladding" if ray["escaped"] else "total internal reflection")),
            hoverinfo="text"))

    escaped = sum(1 for r in rp["rays"] if r["escaped"])
    fig.update_layout(**LAYOUT_3D)
    fig.update_layout(
        height=510,
        margin=dict(l=12, r=16, t=105, b=110),
        title=dict(
            text=(f"Core-cladding ray tracing (R_bend = {rp['R_mm']:.1f} mm, "
                  f"Rc = {rp['Rc_mm']:.2f} mm)<br>"
                  f"<sub>{escaped}/{len(rp['rays'])} rays escape core "
                  f"(critical angle {rp['theta_c_deg']:.2f} deg)</sub>"),
            x=0.0,
            xanchor="left",
            y=1.0,
            yref="paper",
            yanchor="bottom",
            pad=dict(b=14),
            font=dict(size=13),
        ),
        scene=dict(bgcolor=PAPER_BG,
                   xaxis=dict(title="", gridcolor=GRID, showbackground=False),
                   yaxis=dict(title="", gridcolor=GRID, showbackground=False),
                   zaxis=dict(title="", gridcolor=GRID, showbackground=False),
                   camera=dict(eye=dict(x=0.6, y=-1.4, z=0.8)), aspectmode="data"))
    return fig


# --------------------------------------------------------------------------------------
# Model 3 - OTDR
# --------------------------------------------------------------------------------------
def figure_otdr(state: cfg.SystemState, phys: cp.PhysicsResult | None = None,
                compare: bool = False) -> go.Figure:
    """Model 3: simulated OTDR trace, optionally compared with healthy/bend/splice/cut."""
    if phys is None:
        phys = cp.evaluate(state)
    d = cfg.get_design(state.design)
    fig = go.Figure()

    if compare:
        variants = {
            "Healthy link": state.copy(fault_mode="healthy", R_bend_mm=30.0, N_turns=1,
                                       splice_dx_um=2.0, splice_dtheta_deg=0.2),
            "Tight bend (2.2 mm)": state.copy(fault_mode="healthy", R_bend_mm=2.2, N_turns=5),
            "Bad splice (9 um)": state.copy(fault_mode="healthy", splice_dx_um=9.0,
                                            splice_dtheta_deg=1.5, index_gel=False),
            "Full cut at 600 m": state.copy(fault_mode="cut", z_cut_m=600.0),
        }
        colours = ["#39d353", "#f0a202", "#ff7b00", "#ff2d2d"]
        for (label, st), colour in zip(variants.items(), colours):
            tr = cp.otdr_trace(st, d, cp.evaluate(st))
            fig.add_trace(go.Scatter(x=tr["z"], y=tr["trace_dBm"], mode="lines",
                                     line=dict(color=colour, width=2), name=label))
        fig.update_layout(**LAYOUT_2D)
        fig.update_layout(
            height=430,
            title=dict(
                text="Simulated OTDR traces - healthy, bend, splice, cut",
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            xaxis_title="Distance (m)",
            yaxis_title="Backscattered power (dBm)",
        )
    else:
        tr = cp.otdr_trace(state, d, phys)
        fig.add_trace(go.Scatter(x=tr["z"], y=tr["trace_dBm"], mode="lines",
                                 line=dict(color="#39d353", width=2),
                                 name="OTDR trace", fill="tozeroy",
                                 fillcolor="rgba(57,211,83,0.10)"))
        for e in tr["reflections"]:
            idx = int(np.argmin(np.abs(tr["z"] - e["z"])))
            base = tr["trace_dBm"][idx]
            fig.add_trace(go.Scatter(x=[e["z"], e["z"]], y=[base, base + e["height_dB"]],
                                     mode="lines", line=dict(color="#ff2d2d", width=2),
                                     name=e["label"], hovertext=e["label"], hoverinfo="text"))
        fig.add_hline(y=tr["noise_floor_dBm"], line=dict(color="#8b949e", dash="dot", width=1),
                      annotation_text="noise floor", annotation_position="top left")
        fig.update_layout(**LAYOUT_2D)
        fig.update_layout(
            height=430,
            title=dict(
                text=(f"Simulated OTDR trace - {state.fault_mode} link<br>"
                      f"<sub>alpha = {phys.alpha_dB_per_km:.2f} dB/km</sub>"),
                x=0.0,
                xanchor="left",
                y=1.0,
                yref="paper",
                yanchor="bottom",
                pad=dict(b=14),
                font=dict(size=13),
            ),
            xaxis_title="Distance (m)",
            yaxis_title="Backscattered power (dBm)",
        )
    return fig


# --------------------------------------------------------------------------------------
# Loss waterfall (used by the same tab)
# --------------------------------------------------------------------------------------
def figure_loss_waterfall(state: cfg.SystemState, phys: cp.PhysicsResult | None = None) -> go.Figure:
    """Horizontal waterfall of every loss term plus the launch and received power."""
    if phys is None:
        phys = cp.evaluate(state)
    items = [(k, v) for k, v in phys.loss_breakdown.items() if v > 1e-6]
    values = [v for _, v in items]
    max_val = max(values) if values else 1.0
    colours = ["#58a6ff", "#f0a202", "#3fb950", "#8250df", "#ff2d2d", "#8b949e", "#8b949e",
               "#8b949e"]
    fig = go.Figure(go.Bar(x=values, y=[k for k, _ in items], orientation="h",
                           marker_color=colours[:len(items)],
                           text=[f"{v:.2f} dB" for v in values], textposition="outside",
                           cliponaxis=False))
    fig.update_layout(**LAYOUT_2D)
    fig.update_layout(
        title=dict(
            text=(f"Loss budget ({phys.L_total_dB:.2f} dB total)<br>"
                  f"<sub>Pt {phys.P_avg_dBm:.2f} dBm -> Pr {phys.P_rx_dBm:.2f} dBm</sub>"),
            x=0.0,
            xanchor="left",
            y=1.0,
            yref="paper",
            yanchor="bottom",
            pad=dict(b=14),
            font=dict(size=13),
        ),
        xaxis=dict(title="Loss (dB)", range=[0, max_val * 1.24]),
        yaxis=dict(title="", automargin=True),
        margin=dict(l=24, r=55, t=100, b=55),
        height=max(340, 155 + 38 * len(items)),
    )
    return fig


# --------------------------------------------------------------------------------------
# Static export
# --------------------------------------------------------------------------------------
def save_figure(fig: go.Figure, path: str, scale: int = 2) -> str:
    """Write a static PNG of a plotly figure.

    Needs the optional ``kaleido`` package (``pip install kaleido``); the interactive app
    does not need it, only the static export does.
    """
    try:
        fig.write_image(path, scale=scale)
        return path
    except Exception as exc:      # pragma: no cover - depends on the optional package
        raise RuntimeError(
            "static export needs the optional package kaleido: pip install kaleido"
        ) from exc


if __name__ == "__main__":
    st = cfg.default_state("B")
    p = cp.evaluate(st)
    r = route_path(st, p)
    print(f"route points: {len(r['x'])}, events: {[(e['kind'], round(e['z'], 1)) for e in r['events']]}")
    rl = ray_paths(st, p)
    print(f"rays: {len(rl['rays'])}, escaped: {sum(x['escaped'] for x in rl['rays'])}, "
          f"theta_c {rl['theta_c_deg']:.2f} deg, Rc {rl['Rc_mm']:.2f} mm")
    st2 = st.copy(R_bend_mm=2.2, N_turns=5)
    rl2 = ray_paths(st2, cp.evaluate(st2))
    print(f"tight bend: escaped {sum(x['escaped'] for x in rl2['rays'])}/{len(rl2['rays'])}, "
          f"loss {cp.evaluate(st2).L_bend_dB:.2f} dB")
    print("figures:", len(figure_link_3d(st, p).data), len(figure_ray_leak(st, p).data),
          len(figure_otdr(st, p).data), len(figure_loss_waterfall(st, p).data))
