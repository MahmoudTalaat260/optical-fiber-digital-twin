# Optical Fibre Digital Twin & Physical-Layer Simulator

100 Mb/s NRZ-OOK over 1 km of OM3 multimode fibre at 850 nm, with **Design A (LED,
Broadcom HFBR-1414Z)** against **Design B (VCSEL, TT/Optek OPV314AT)**, a **PIN + TIA
receiver** (OPF482 + OPA858 + 4th-order Bessel + 2x OPA855 + TLV3601) and a target
**BER <= 1e-9**.

Nine program files plus a verification suite, ten report figures, and a Streamlit dashboard
with a 3D cable view, ray-leakage visualiser, live OTDR and optical oscilloscope.

## Install

```bash
cd optical_fiber_digital_twin
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.10 or newer. `kaleido` is optional and only needed for the static PNG export of the
Plotly 3D views (`pip install kaleido`).

## Verify the physics

```bash
python verify_physics.py
```

Prints the verification log used in the report appendix and exits non-zero if any check
fails. It ends with `ALL PHYSICS CHECKS PASSED`.

## Generate the report figures and tables

```bash
python main.py            # verification + analyses + 10 figures + tables   (~15 s)
python main.py --fast     # same without the 1000-run Monte Carlo figure
```

Outputs land in `outputs/`:

| File | What it is |
| --- | --- |
| `fig1_time_waveforms.png` ... `fig10_cable_faults_and_otdr.png` | the ten 300 dpi report figures |
| `comparison_table.csv` / `.md` | theory versus simulation, both designs |
| `budget_table.md` | the locked link budget, both designs |
| `fault_analysis.md` | bend, splice, cut, heat, ageing and upgrade cases |
| `led_vs_laser.md` | the two designs under identical conditions |
| `parameter_table.md` | every datasheet number with its source |
| `run_summary.md` | what the run produced and the locked numbers |
| `experimental_results_template.csv` | Option C lab-data template |

## Launch the 3D dashboard

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (default `http://localhost:8501`).

Sidebar panels: **1 System and source**, **2 3D cable and mechanical faults**,
**3 Environment and receiver**, plus **0 Quick demo presets** for the defence
(Nominal 100 Mb/s / 1 km, Tight Macrobend Stress, Misaligned Splice, Fiber Cut at 600 m,
High-Temp 75 C + 10 yr Aging, Task 9 Upgraded Link).

Tabs: **1** 3D Cable & Fault Lab, **2** Live Optical Oscilloscope, **3** Noise, BER &
Thermal Stress, **4** Design Space & LED vs Laser, **5** Yield, Task 9 & Export.

## Files

| File | Role |
| --- | --- |
| `config.py` | locked parameter set (datasheets with sources), engineering constants, `SystemState`, presets, the power convention |
| `coupled_physics.py` | master coupling engine: thermal -> wavelength -> attenuation -> power -> dispersion -> noise -> Q -> BER -> sensitivity -> margin, plus the power profile and OTDR trace |
| `fiber_3d.py` | Plotly 3D link, ray-leakage visualiser, OTDR plot, loss waterfall |
| `simulator.py` | PRBS-11 time-domain link, CDR, eye metrics, three BER methods, MMSE FFE |
| `advanced_analysis.py` | step/frequency bench, design-space map, Monte Carlo yield, Task 9 upgrades, Option C bridge |
| `verify_physics.py` | 27 automated physics checks |
| `plots.py` | the ten report figures |
| `app.py` | the Streamlit dashboard |
| `main.py` | one-command full report run |
| `requirements.txt` | dependencies |

## The locked numbers

Average NRZ-OOK power is the anchor (`Pt_avg = P_mark - 3.01 dB`); the mark and space levels
are derived from it and the linear extinction ratio,
`P1 = 2r/(r+1) Pt_avg` and `P0 = 2/(r+1) Pt_avg`, so the average never drifts and the ER is
charged once.

| | Design A (LED) | Design B (VCSEL) |
| --- | --- | --- |
| Mark figure (peak) | -15.8 dBm at 60 mA | 0.60 mW at 9 mA |
| Average launched power | -18.81 dBm | -5.23 dBm |
| Total channel loss | 7.6 dB | 7.6 dB |
| Received average power | -26.41 dBm | -12.84 dBm |
| Design sensitivity (1e-9) | -32.0 dBm | -32.0 dBm |
| Power margin (average basis) | **5.6 dB** | **19.2 dB** |
| Power margin (peak basis) | 8.6 dB | 22.2 dB |
| Extinction ratio | 10 dB | 7 (8.45 dB) |
| System bandwidth / rise time | 52 MHz / 6.72 ns | 68 MHz / 5.12 ns |
| Verdict | fails the 3 dB rule in the worst case (2.6 dB) | selected |

Two bend radii are tracked separately: the **optical critical radius** `Rc = a/Delta = 2.67 mm`
inside the loss model, and a **mechanical safe bend radius of 15 mm** that raises a warning
long before the optical loss matters, because the glass breaks first.

## Physics conventions worth knowing

- Noise variances are summed as variances, never as RMS values; the signal-dependent shot
  and RIN terms are evaluated per level and per sample.
- The receiver noise is integrated over the real TIA + Bessel response, which is why the
  amplifier `enC` term (not the thermal noise of `Rf`) dominates: sigma = 35.6 nA at the
  78.6 MHz receiver bandwidth, matching the reference report.
- The ageing allowance is a reserve: it is consumed exactly as fast as the age slider derates
  the source, so ageing is never counted twice.
- The macrobend model is a calibrated engineering model (exponential radiation tail above
  `Rc`, steep `u^-3` branch below it), not a datasheet curve. It is labelled as such in the
  code and in the Task 8 discussion.
- The TIA swing is checked against the OPA858 2.5 Vpp limit on a short link, and the check
  trips at `Rf = 50 kohm`.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'streamlit'`** - activate the virtual environment
  and re-run `pip install -r requirements.txt`.
- **Static 3D export fails** - install `kaleido`; the interactive dashboard does not need it.
- **The dashboard feels slow on first load** - the first run builds the PRBS frame, the
  receiver response and the BER curve; later reruns are cached.
- **`streamlit: command not found`** - use `python -m streamlit run app.py`.
