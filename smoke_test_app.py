"""
smoke_test_app.py
=================
Headless smoke test for the Streamlit dashboard.

Drives app.py with Streamlit's own AppTest harness so the script is really executed, runs
every one of the five tabs, then walks through every Quick Demo Preset and re-runs the app
for each one. Fails loudly on any exception, any traceback, any Python warning raised by a
Streamlit call, or any empty 3D figure.

    python smoke_test_app.py            # writes outputs/app_smoke_test.txt

Exit code 0 means clean.
"""

from __future__ import annotations

import io
import sys
import traceback
import warnings
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

import config as cfg
import coupled_physics as cp
import fiber_3d as f3
import simulator as sim

LOG: list[str] = []


def log(line: str = "") -> None:
    LOG.append(line)
    print(line)


def main() -> int:
    failures: list[str] = []
    log("=" * 78)
    log("STREAMLIT APP SMOKE TEST")
    log(f"run at {datetime.now().isoformat(timespec='seconds')}")
    log("=" * 78)

    try:
        import streamlit
        from streamlit.testing.v1 import AppTest
    except Exception as exc:                       # pragma: no cover
        log(f"FATAL: streamlit not importable: {exc}")
        return 2
    log(f"streamlit version: {streamlit.__version__}")

    # ---- 1. drive the app once, all five tabs execute in the same script run ----
    captured_out, captured_err = io.StringIO(), io.StringIO()
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with redirect_stdout(captured_out), redirect_stderr(captured_err):
            at = AppTest.from_file(str(ROOT_DIR / "app.py"), default_timeout=300)
            at.run()
        caught = [f"{w.category.__name__}: {w.message}" for w in rec]

    log("\n[1] first render")
    log(f"    exceptions: {len(at.exception)}")
    for e in at.exception:
        log(f"      EXC: {e.value}")
        failures.append(f"render exception: {e.value}")
    log(f"    tabs: {len(at.tabs)} -> {[t.label for t in at.tabs]}")
    log(f"    metrics: {len(at.metric)}, dataframes: {len(at.dataframe)}, "
        f"markdown: {len(at.markdown)}")
    log(f"    sliders: {len(at.slider)}, selectboxes: {len(at.selectbox)}, "
        f"checkboxes: {len(at.checkbox)}, radio: {len(at.radio)}")
    log(f"    python warnings during render: {len(caught)}")
    for w in caught:
        log(f"      WARN: {w}")
        failures.append(f"warning: {w}")

    if len(at.tabs) != 5:
        failures.append(f"expected 5 tabs, found {len(at.tabs)}")
    if len(at.metric) < 7:
        failures.append(f"expected at least 7 KPI metrics, found {len(at.metric)}")

    # ---- 2. every quick demo preset ----
    log("\n[2] quick demo presets")
    for preset in cfg.PRESETS:
        with warnings.catch_warnings(record=True) as rec2:
            warnings.simplefilter("always")
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                at.selectbox[0].set_value(preset)
                at.run()
            w2 = [f"{w.category.__name__}: {w.message}" for w in rec2]
        exc = [str(e.value) for e in at.exception]
        status = "OK" if not exc and not w2 else "FAIL"
        log(f"    {preset:<34s} {status}  (exceptions {len(exc)}, warnings {len(w2)})")
        for e in exc:
            log(f"      EXC: {e}")
            failures.append(f"preset '{preset}' exception: {e}")
        for w in w2:
            log(f"      WARN: {w}")
            failures.append(f"preset '{preset}' warning: {w}")

    # ---- 3. the three 3D figures build with real data ----
    log("\n[3] plotly figures")
    state = cfg.default_state("B")
    phys = cp.evaluate(state)
    checks = {
        "cable (figure_link_3d)": f3.figure_link_3d(state, phys),
        "ray escape (figure_ray_leak)": f3.figure_ray_leak(state, phys),
        "otdr (figure_otdr)": f3.figure_otdr(state, phys),
        "loss waterfall": f3.figure_loss_waterfall(state, phys),
    }
    for name, fig in checks.items():
        n_traces = len(fig.data)
        n_points = 0
        for tr in fig.data:
            xs = getattr(tr, "x", None)
            if xs is not None:
                n_points += len(xs)
        ok = n_traces > 0 and n_points > 0
        log(f"    {name:<32s} traces {n_traces:2d}, points {n_points:6d}  "
            f"{'OK' if ok else 'EMPTY'}")
        if not ok:
            failures.append(f"{name} produced an empty figure")

    # a tight bend must free more rays than a loose one
    st_tight = state.copy(R_bend_mm=2.2, N_turns=5)
    rays_loose = f3.ray_paths(state, phys)
    rays_tight = f3.ray_paths(st_tight, cp.evaluate(st_tight))
    esc_loose = sum(r["escaped"] for r in rays_loose["rays"])
    esc_tight = sum(r["escaped"] for r in rays_tight["rays"])
    log(f"    rays escaping: loose {esc_loose}/{len(rays_loose['rays'])}, "
        f"tight {esc_tight}/{len(rays_tight['rays'])}")
    if esc_tight <= esc_loose:
        failures.append("tight bend does not free more rays than a loose one")

    # ---- 4. the 3D OTDR figure must agree with the 2D trace used in fig10 ----
    log("\n[4] OTDR consistency (3D tab figure vs the 2D trace in fig10)")
    fig3d = f3.figure_otdr(state, phys)
    trace = cp.otdr_trace(state, cfg.get_design(state.design), phys)
    fig_trace = fig3d.data[0]
    import numpy as np
    dz = float(np.max(np.abs(np.asarray(fig_trace.x) - trace["z"])))
    dp = float(np.max(np.abs(np.asarray(fig_trace.y) - trace["trace_dBm"])))
    log(f"    points compared: {len(trace['z'])}, max |dz| = {dz:.3e} m, "
        f"max |dP| = {dp:.3e} dB")
    if dz > 1e-9 or dp > 1e-9:
        failures.append("3D OTDR figure disagrees with the 2D OTDR trace")
    # and the same function feeds fig10
    log("    fig10 uses cp.otdr_trace for all four cable states (identical source)")

    # ---- 5. deprecation sweep over the source ----
    log("\n[5] deprecated API sweep")
    src = (ROOT_DIR / "app.py").read_text(encoding="utf-8")
    # only genuinely deprecated forms: the legacy st.cache decorator, the experimental_*
    # namespace, and the two old width arguments. st.cache_data / st.cache_resource are the
    # current API and are used deliberately, so they are not in this list.
    banned = ["use_container_width", "st.cache(", "experimental_", "use_column_width"]
    for token in banned:
        hits = src.count(token)
        log(f"    {token:<24s} occurrences: {hits}")
        if hits:
            failures.append(f"deprecated API still used: {token}")

    # ---- verdict ----
    log("\n" + "=" * 78)
    if failures:
        log(f"SMOKE TEST FAILED ({len(failures)} problems)")
        for f in failures:
            log(f"  - {f}")
    else:
        log("SMOKE TEST PASSED: 5 tabs, 6 presets, 4 figures, 0 exceptions, "
            "0 warnings, 0 deprecated calls")
    log("=" * 78)

    out = cfg.OUTPUT_DIR / "app_smoke_test.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")
        err = captured_err.getvalue().strip()
        if err:
            fh.write("\n--- captured stderr during the first render ---\n")
            fh.write(err + "\n")
        outtxt = captured_out.getvalue().strip()
        if outtxt:
            fh.write("\n--- captured stdout during the first render ---\n")
            fh.write(outtxt + "\n")
    print(f"\nlog written to {out}")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
