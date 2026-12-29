"""
config.py
=========
Locked parameter set for the 100 Mb/s NRZ-OOK, 1 km OM3 multimode link at 850 nm.

Every datasheet number in this file is traceable to the group's reference project
report (``Optoelectronics_Final_Project_Ahmed_Tarboush.pdf``), cited in the
``source`` field of each specification block by section and table:

    [R3.1]  Section 3, Table 1   - assignment baseline (rate, length, wavelength, BER, budgets)
    [R4.1]  Section 4.1, Table 3 - optical source comparison (LED vs VCSEL)
    [R4.2]  Section 4.2          - Corning ClearCurve OM3 50/125 fibre
    [R4.3]  Section 4.3          - OPF482 silicon PIN photodiode
    [R4.4]  Section 4.4          - OPA858 transimpedance amplifier
    [R4.5]  Section 4.5          - VCSEL / LED driver circuits
    [R4.6]  Section 4.6          - 4th-order Bessel filter, post amplifier, comparator
    [R5]    Section 5            - governing equations
    [R6.1]  Section 6.1, Table 5 - optical power budget (total channel loss 7.6 dB)
    [R6.2]  Section 6.2, Table 6 - rise-time / bandwidth budget
    [R7.3]  Section 7.3          - refined noise model (sigma = 35.6 nA, Bn = 81.5 MHz)
    [R7.4]  Section 7.4          - BER vs received power, receiver sensitivity
    [R9.6]  Section 9.6          - simulated rise times and bandwidths
    [R9.11] Section 9.11         - assumptions and limitations (RIN -123 dB/Hz)

Numbers that no datasheet supplies are collected in ``COUPLING_CONSTANTS`` and are
labelled "engineering constant" there. They are documented modelling choices, not
datasheet values, and the Task 8 discussion repeats that distinction.

POWER CONVENTION (locked with the group, used in every table, figure and file)
-----------------------------------------------------------------------------
The average NRZ-OOK power is the primary anchor and is half the datasheet mark figure:

    Pt_avg = P_mark / 2                       (3.01 dB below the peak, 50 % mark density)

and the level of a 1 bit and a 0 bit are derived from that average and the LINEAR
extinction ratio r = 10^(ER_dB/10):

    P1 = (2 r / (r + 1)) * Pt_avg             P0 = (2 / (r + 1)) * Pt_avg

so the average is conserved exactly wherever the ER slider sits, and the extinction ratio is
charged exactly once - through the eye levels, the shot noise and the receiver penalty. The
chain then closes by hand:

    Pt_avg = P_mark - 3.01 dB
    Pr_avg = Pt_avg - L_total                 (L_total = 7.6 dB at nominal)
    Margin = Pr_avg - S                       (S = -32.0 dBm design sensitivity)

The peak basis is reported alongside it (Pr_peak = P1 - L_total). Average and peak differ by
the finite-ER factor 10 log10((r + 1) / 2), which is 2.6 dB at both ER 10 dB and ER 8.45 dB.

Units are SI unless the field name carries its unit in the name.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path

# --------------------------------------------------------------------------------------
# Physical constants
# --------------------------------------------------------------------------------------
Q_E = 1.602176634e-19      # C      elementary charge
K_B = 1.380649e-23         # J/K    Boltzmann constant
H_PLANCK = 6.62607015e-34  # J s    Planck constant
C_LIGHT = 299792458.0      # m/s    speed of light in vacuum
T0_K = 273.15              # K      Celsius offset

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def dbm(power_w: float) -> float:
    """Optical power in W -> dBm."""
    return 10.0 * math.log10(max(power_w, 1e-30) / 1e-3)


def w_from_dbm(power_dbm: float) -> float:
    """Optical power in dBm -> W."""
    return 1e-3 * 10.0 ** (power_dbm / 10.0)


# --------------------------------------------------------------------------------------
# Engineering constants (no datasheet value exists for these - documented modelling choices)
# --------------------------------------------------------------------------------------
COUPLING_CONSTANTS = {
    "n1_850nm": {
        "value": 1.4625,
        "unit": "-",
        "note": "Ge-doped silica core index at 850 nm; sets n2 and Delta together with NA",
    },
    "bessel_3db_factor": {
        "value": 1.045,
        "unit": "-",
        "note": "true -3 dB frequency of the 4th-order Bessel normalised to its 80 MHz "
                "cut-off; calibrated so the cascade reproduces [R7.3] B_R = 78.6 MHz",
    },
    "noise_bw_factor": {
        "value": 1.037,
        "unit": "-",
        "note": "B_n / B_R for the TIA + Bessel cascade, calibrated to [R7.3] B_n = 81.5 MHz",
    },
    "led_R_th": {
        "value": 250.0,
        "unit": "C/W",
        "note": "junction-to-ambient thermal resistance of the plastic-encapsulated "
                "HFBR-1414Z package (group value, corrected from 90 C/W)",
    },
    "vcsel_R_th": {
        "value": 800.0,
        "unit": "C/W",
        "note": "junction-to-case thermal resistance of the OPV314AT on its submount "
                "(group value, unchanged)",
    },
    "mechanical_safe_bend_radius": {
        "value": 15.0,
        "unit": "mm",
        "note": "mechanical minimum bend radius for installed OM3 cable. This is a "
                "MECHANICAL warning line, separate from the optical critical radius "
                "Rc = a/Delta = 2.67 mm: the glass breaks long before the optical loss "
                "starts to matter",
    },
    "led_dlam_dT": {
        "value": 0.25,
        "unit": "nm/C",
        "note": "mid of the 0.2-0.3 nm/C band quoted for AlGaAs LEDs",
    },
    "vcsel_dlam_dT": {
        "value": 0.06,
        "unit": "nm/C",
        "note": "low end of the 0.06-0.1 nm/C band quoted for 850 nm VCSELs",
    },
    "vcsel_dIth_dT": {
        "value": 0.01,
        "unit": "1/C",
        "note": "relative threshold-current growth with junction temperature",
    },
    "led_aging": {
        "value": 0.067,
        "unit": "dB/yr",
        "note": "1 dB over the 15 year service life the brief asks for",
    },
    "vcsel_aging": {
        "value": 0.05,
        "unit": "dB/yr",
        "note": "slope-efficiency degradation, ~1 dB over 20 years",
    },
    "led_RIN": {
        "value": -125.0,
        "unit": "dB/Hz",
        "note": "LED relative intensity noise (broadband spontaneous emission)",
    },
    "vcsel_RIN": {
        "value": -123.0,
        "unit": "dB/Hz",
        "note": "VCSEL RIN from [R9.11]",
    },
    "bend_calibration": {
        "value": 0.8,
        "unit": "dB",
        "note": "excess loss per turn at the critical radius Rc = a/Delta",
    },
    "bend_tail_slope": {
        "value": 2.0,
        "unit": "-",
        "note": "exponential decay of bend loss per turn above Rc",
    },
    "bend_steep_power": {
        "value": 3.0,
        "unit": "-",
        "note": "power law of the steep branch below Rc",
    },
    "splice_intrinsic": {
        "value": 0.02,
        "unit": "dB",
        "note": "intrinsic fusion-splice loss floor",
    },
    "emi_noise_full_scale": {
        "value": 2.0e-9,
        "unit": "A",
        "note": "input-referred EMI pickup at worst shielding (emi_index = 1)",
    },
    "spontaneous_floor": {
        "value": 2.0e-6,
        "unit": "W",
        "note": "VCSEL spontaneous emission floor when the bias sits below threshold",
    },
}


def coupling(name: str) -> float:
    """Return the numeric value of a documented coupling constant."""
    return float(COUPLING_CONSTANTS[name]["value"])


# --------------------------------------------------------------------------------------
# Specification dataclasses
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceSpec:
    """Optical source: Design A LED or Design B VCSEL."""

    key: str                       # "A" or "B"
    label: str                     # human label
    part: str                      # manufacturer part number
    peak_lambda_nm: float          # nominal peak wavelength
    lambda_min_nm: float           # datasheet range
    lambda_max_nm: float
    slope_W_per_A: float           # effective P/I slope at the operating point
    slope_datasheet_W_per_A: float # datasheet nominal slope (kept for the worst case)
    I_ref_mA: float                # current at which the coupled power is quoted
    P_mark_W: float                # MARK (peak) coupled power at the operating drive
    I_th_mA: float                 # threshold current (0 for LED)
    I_bias_default_mA: float       # default bias / peak drive current
    mod_depth_default: float       # default modulation depth (I1 = I0*(1+m))
    t_rise_s: float                # 10-90 % rise time of driver + source
    t_fall_s: float
    B_mod_Hz: float                # source modulation bandwidth
    spectral_width_nm: float       # FWHM
    Vf_V: float                    # forward voltage at the operating current
    temp_coeff_dB_per_C: float     # optical power temperature coefficient
    R_th_C_per_W: float            # thermal resistance (engineering constant)
    dlam_dT_nm_per_C: float        # wavelength thermal drift
    aging_dB_per_yr: float         # ageing degradation rate
    RIN_dB_per_Hz: float           # relative intensity noise
    ER_dB_default: float           # extinction ratio at the default bias
    P_avg_dBm: float               # nominal average launched power = P_mark - 3.01 dB
    P_mark_dBm: float              # nominal mark (peak) launched power
    P_avg_worst_dBm: float         # worst-case average launched power
    price_usd: float
    drive_note: str
    source: str


@dataclass(frozen=True)
class FiberSpec:
    """Corning ClearCurve OM3 50/125 um multimode fibre."""

    name: str = "Corning ClearCurve OM3 50/125 um"
    core_radius_um: float = 25.0
    cladding_radius_um: float = 62.5
    NA: float = 0.200
    NA_tol: float = 0.015
    n1: float = 1.4625                       # engineering constant, see COUPLING_CONSTANTS
    alpha_850_dB_per_km: float = 3.5         # cabled design value [R4.2]
    alpha_bare_850_dB_per_km: float = 2.3    # bare fibre [R4.2]
    rayleigh_fraction: float = 0.657         # 2.3 / 3.5, the lambda^-4 part of the cabled loss
    OFL_MHz_km: float = 1500.0               # overfilled launch, LED [R4.2]
    EMB_MHz_km: float = 2000.0               # effective modal bandwidth, VCSEL [R4.2]
    D_ps_per_nm_km: float = 100.0            # material dispersion at 820-850 nm [R3.1]
    microbend_dB_per_km: float = 0.0         # extra pressure-induced loss (slider)
    source: str = "[R4.2] Section 4.2, [R3.1] Section 3"

    @property
    def n2(self) -> float:
        return math.sqrt(max(self.n1 ** 2 - self.NA ** 2, 1.0))

    @property
    def delta(self) -> float:
        """Relative index difference Delta = (n1^2 - n2^2) / (2 n1^2)."""
        return (self.n1 ** 2 - self.n2 ** 2) / (2.0 * self.n1 ** 2)

    @property
    def R_critical_mm(self) -> float:
        """Snyder-Love critical bend radius Rc = a / Delta (metres -> mm)."""
        return self.core_radius_um / self.delta / 1000.0


@dataclass(frozen=True)
class ReceiverSpec:
    """OPF482 PIN + OPA858 TIA + 4th-order Bessel + 2x OPA855 + TLV3601."""

    pin_part: str = "TT/Optek OPF482"
    tia_part: str = "TI OPA858IDSGR"
    R_A_per_W: float = 0.45                  # minimum responsivity at 850 nm [R4.3]
    R_A_per_W_typ: float = 0.55
    Id_nA_typ: float = 0.1
    Id_nA_max: float = 5.0
    Cj_pF_at_5V: float = 2.0                 # maximum junction capacitance at 5 V [R4.3]
    Cj_typ_pF_at_5V: float = 1.5
    V_junction: float = 0.7                  # junction potential for the C(V) law
    Cin_pF: float = 0.8                      # OPA858 input capacitance [R4.4]
    Cstray_pF: float = 0.5                   # board + package stray [R4.4]
    t_pd_s: float = 2.0e-9                   # PIN rise time [R4.3]
    GBW_Hz: float = 5.5e9                    # OPA858 gain-bandwidth product [R4.4]
    A0_dB: float = 75.0                      # open-loop gain [R4.4]
    en_V_per_rtHz: float = 2.5e-9            # input voltage noise density [R4.4]
    Rf_ohm: float = 4.99e3                   # feedback resistor [R4.4]
    Cf_pF: float = 0.2                       # feedback capacitor [R4.4]
    bessel_order: int = 4
    bessel_fc_Hz: float = 80e6               # 4th-order Bessel cut-off [R4.6]
    post_gain: float = 100.0                 # two OPA855 stages, 10 each [R4.6]
    post_en_V_per_rtHz: float = 0.98e-9
    comparator: str = "TI TLV3601"
    comparator_offset_mV: float = 5.0
    B_TIA_ref_Hz: float = 218e6              # model value [R4.4], [R13]
    B_R_ref_Hz: float = 78.6e6               # [R7.3]
    Bn_ref_Hz: float = 81.5e6                # [R7.3]
    sigma_ref_A: float = 35.6e-9             # refined total input-referred noise [R7.3]
    sigma_hand_A: float = 23.6e-9            # hand calculation at 70 MHz [R7.2]
    V_supply: float = 5.0                    # OPA858 rail [R4.4]
    source: str = "[R4.3] Section 4.3, [R4.4] Section 4.4, [R4.6] Section 4.6, [R7.3] Section 7.3"


@dataclass(frozen=True)
class MechanicalSpec:
    """Cable plant: connectors, splices, bends, allowances, faults."""

    n_connectors: int = 2                    # two mated ST pairs [R3.1]
    conn_factory_dB: float = 0.30            # good factory-polished pair [R4.7]
    conn_tolerance_dB: float = 0.45          # worst-case extra mating loss -> 0.75 dB total
    n_splices: int = 2                       # two fusion splices [R3.1]
    splice_dx_um: float = 2.0                # lateral offset that reproduces 0.30 dB
    splice_dtheta_deg: float = 0.2
    splice_gap_um: float = 5.0
    index_gel: bool = True
    splice_intrinsic_dB: float = 0.02
    R_bend_mm: float = 30.0                  # one loose loop in the tray
    N_turns: int = 1
    z_bend_m: float = 300.0
    age_allowance_dB: float = 1.0            # consumed as the age slider derates the source
    repair_splice_allowance_dB: float = 0.6  # two future repair splices [R3.1]
    bend_temp_allowance_dB: float = 0.4      # bend / temperature reserve [R3.1]
    fault_mode: str = "healthy"              # healthy | crack | cut
    z_cut_m: float = 600.0
    crack_loss_dB: float = 6.0
    cut_loss_dB: float = 65.0
    source: str = "[R3.1] Section 3, [R4.7] Section 4.7, TIA-568.3-D"


@dataclass(frozen=True)
class DesignSpec:
    """One complete design: source + fibre + receiver + cable plant."""

    key: str
    label: str
    source: SourceSpec
    fiber: FiberSpec
    receiver: ReceiverSpec
    mechanical: MechanicalSpec
    budget_loss_dB: float                    # 7.6 dB reference channel loss [R6.1]
    sensitivity_ref_dBm: float               # reference sensitivity at 1e-9 [R7.4]
    Pr_ref_dBm: float                        # reference received power [R6.1]
    margin_ref_dB: float                     # reference nominal margin [R6.1]
    margin_worst_dB: float                   # reference worst-case margin [R6.1]
    t_sys_ref_ns: float                      # reference system rise time [R6.2]
    B_sys_ref_MHz: float                     # reference system bandwidth [R6.2]
    ISI_penalty_ref_dB: float                # reference ISI penalty [R7.4]
    selected: bool                           # Design B is the selected design [R10.1]


# --------------------------------------------------------------------------------------
# Design A - LED (Broadcom HFBR-1414Z)
# --------------------------------------------------------------------------------------
LED_SOURCE = SourceSpec(
    key="A",
    label="Design A: LED (Broadcom HFBR-1414Z)",
    part="Broadcom HFBR-1414Z",
    peak_lambda_nm=820.0,
    lambda_min_nm=792.0,
    lambda_max_nm=865.0,
    slope_W_per_A=0.44e-6 * 1e3,        # 0.44 uW/mA -> 4.4e-4 W/A
    slope_datasheet_W_per_A=0.44e-6 * 1e3,
    I_ref_mA=60.0,
    P_mark_W=w_from_dbm(-15.8),         # 26.3 uW MARK (peak) coupled into 50/125 um
    I_th_mA=0.0,                        # LED is linear above ~1 mA; modelled as ideal P/I
    I_bias_default_mA=60.0,             # peak drive current
    mod_depth_default=9.0,              # I0 = I1/10 -> 10 dB extinction ratio
    t_rise_s=3.0e-9,                    # with the recommended peaking network [R4.1]
    t_fall_s=3.0e-9,
    B_mod_Hz=117e6,
    spectral_width_nm=35.0,             # wide AlGaAs LED spectrum (group value, 35 nm)
    Vf_V=1.70,
    temp_coeff_dB_per_C=-0.006,
    R_th_C_per_W=coupling("led_R_th"),
    dlam_dT_nm_per_C=coupling("led_dlam_dT"),
    aging_dB_per_yr=coupling("led_aging"),
    RIN_dB_per_Hz=coupling("led_RIN"),
    ER_dB_default=10.0,
    P_avg_dBm=-18.81,                   # = -15.8 - 3.01 dB (half the mark level)
    P_mark_dBm=-15.8,
    P_avg_worst_dBm=-21.81,
    price_usd=27.0,
    drive_note="4x SN74ACT04 sections + series resistor + RC peaking + pre-bias [R4.5]",
    source="[R4.1] Section 4.1 / Table 3, [R6.1] Table 5",
)

# --------------------------------------------------------------------------------------
# Design B - VCSEL (TT/Optek OPV314AT)
# --------------------------------------------------------------------------------------
VCSEL_SOURCE = SourceSpec(
    key="B",
    label="Design B: VCSEL (TT/Optek OPV314AT)",
    part="TT/Optek OPV314AT",
    peak_lambda_nm=850.0,
    lambda_min_nm=840.0,
    lambda_max_nm=860.0,
    slope_W_per_A=0.60e-3 / (9.0e-3 - 2.0e-3),   # anchored: 0.60 mW mark at I1 = 9 mA
    slope_datasheet_W_per_A=60e-6 * 1e3,         # datasheet minimum slope, worst case
    I_ref_mA=7.0,
    P_mark_W=0.60e-3,                   # MARK coupled power at the operating drive
    I_th_mA=2.0,                        # mid-range of the 0.8-3 mA threshold [R4.1]
    I_bias_default_mA=3.0,              # I0, above the 3.0 mA maximum threshold
    mod_depth_default=2.0,              # I1 = 9 mA
    t_rise_s=90e-12,                    # source only; the driver dominates [R4.1]
    t_fall_s=120e-12,
    B_mod_Hz=2.5e9,                     # rated > 2.5 Gb/s [R4.1]
    spectral_width_nm=0.85,
    Vf_V=1.94,                          # at 9 mA (1.68 V at 3 mA, Rs = 35 ohm) [R4.5]
    temp_coeff_dB_per_C=-0.0218,        # -0.5 %/C expressed in dB/C (10*log10(0.995))
    R_th_C_per_W=coupling("vcsel_R_th"),
    dlam_dT_nm_per_C=coupling("vcsel_dlam_dT"),
    aging_dB_per_yr=coupling("vcsel_aging"),
    RIN_dB_per_Hz=coupling("vcsel_RIN"),
    ER_dB_default=8.45,                 # ER = 7 linear [R4.1]
    P_avg_dBm=-5.23,                    # = 0.30 mW = half the 0.60 mW mark level
    P_mark_dBm=-2.22,
    P_avg_worst_dBm=-10.40,
    price_usd=31.0,
    drive_note="SN74LVC1G06 open-drain + Rb 536 ohm + Rm 200 ohm, 3.3 V [R4.5]",
    source="[R4.1] Section 4.1 / Table 3, [R6.1] Table 5",
)

OM3 = FiberSpec()
RX = ReceiverSpec()
MECH = MechanicalSpec()

DESIGN_A = DesignSpec(
    key="A",
    label="Design A: LED (HFBR-1414Z)",
    source=LED_SOURCE,
    fiber=OM3,
    receiver=RX,
    mechanical=MECH,
    budget_loss_dB=7.6,
    sensitivity_ref_dBm=-32.0,
    Pr_ref_dBm=-26.41,
    margin_ref_dB=5.6,
    margin_worst_dB=2.6,
    t_sys_ref_ns=6.72,
    B_sys_ref_MHz=52.0,
    ISI_penalty_ref_dB=0.58,
    selected=False,
)

DESIGN_B = DesignSpec(
    key="B",
    label="Design B: VCSEL (OPV314AT)",
    source=VCSEL_SOURCE,
    fiber=OM3,
    receiver=RX,
    mechanical=MECH,
    budget_loss_dB=7.6,
    sensitivity_ref_dBm=-32.0,
    Pr_ref_dBm=-12.83,
    margin_ref_dB=19.2,
    margin_worst_dB=14.0,
    t_sys_ref_ns=5.12,
    B_sys_ref_MHz=68.0,
    ISI_penalty_ref_dB=0.02,
    selected=True,
)

DESIGNS = {"A": DESIGN_A, "B": DESIGN_B}


def get_design(key: str) -> DesignSpec:
    """Return the design specification for key 'A' or 'B'."""
    k = str(key).strip().upper()[:1]
    if k not in DESIGNS:
        raise ValueError(f"unknown design {key!r}; use 'A' (LED) or 'B' (VCSEL)")
    return DESIGNS[k]


# --------------------------------------------------------------------------------------
# Runtime state - every slider in the dashboard is a field here
# --------------------------------------------------------------------------------------
@dataclass
class SystemState:
    """All real-world variables the simulator evaluates. Defaults reproduce the report."""

    design: str = "B"

    # --- system & source -----------------------------------------------------------
    Rb_Mbps: float = 100.0
    I_drive_mA: float = 3.0          # bias (VCSEL) or peak drive (LED) current
    mod_depth: float = 2.0           # I1 = I0 * (1 + mod_depth)
    age_years: float = 0.0
    R_th_C_per_W: float | None = None  # None -> design default
    self_heating: bool = True        # False -> datasheet basis, T_j = T_amb

    # --- fibre & cable plant -------------------------------------------------------
    L_km: float = 1.0
    R_bend_mm: float = 30.0
    N_turns: int = 1
    z_bend_m: float = 300.0
    n_splices: int = 2
    splice_dx_um: float = 2.0
    splice_dtheta_deg: float = 0.2
    splice_gap_um: float = 5.0
    index_gel: bool = True
    n_connectors: int = 2
    conn_tolerance: float = 1.0      # 0..1 fraction of the 0.45 dB mating tolerance
    conn_contam_dB: float = 0.0      # per pair dust / contamination
    microbend_dB_per_km: float = 0.0
    fault_mode: str = "healthy"      # healthy | crack | cut
    z_cut_m: float = 600.0
    crack_loss_dB: float = 6.0

    # --- environment & receiver ----------------------------------------------------
    T_amb_C: float = 25.0
    V_rev_V: float = 5.0
    Rf_kohm: float = 4.99
    B_TIA_MHz: float = 218.0
    ambient_light_uW: float = 0.0
    emi_index: float = 0.0           # 0 = perfect shielding, 1 = worst case

    # --- Task 9 equaliser ----------------------------------------------------------
    ffe_taps: int = 0                # 0, 3 or 5

    # --- simulation ----------------------------------------------------------------
    noise_seed: int = 7
    sps: int = 32
    nbits: int = 2047                # PRBS-11

    def copy(self, **changes) -> "SystemState":
        """Return a copy with the given fields replaced."""
        return replace(self, **changes)

    def validate(self) -> None:
        if self.design.upper() not in DESIGNS:
            raise ValueError("design must be 'A' or 'B'")
        if self.Rb_Mbps <= 0:
            raise ValueError("Rb_Mbps must be positive")
        if self.L_km <= 0:
            raise ValueError("L_km must be positive")
        if not 0.0 <= self.emi_index <= 1.0:
            raise ValueError("emi_index must be within [0, 1]")
        if self.fault_mode not in ("healthy", "crack", "cut"):
            raise ValueError("fault_mode must be healthy, crack or cut")
        if self.ffe_taps not in (0, 3, 5):
            raise ValueError("ffe_taps must be 0, 3 or 5")
        if self.I_drive_mA <= 0:
            raise ValueError("I_drive_mA must be positive")


def default_state(design: str = "B") -> SystemState:
    """A state that reproduces the reference report for the given design."""
    d = get_design(design)
    return SystemState(
        design=d.key,
        I_drive_mA=d.source.I_bias_default_mA,
        mod_depth=d.source.mod_depth_default,
        R_th_C_per_W=d.source.R_th_C_per_W,
    )


# --------------------------------------------------------------------------------------
# One-click demo presets for the defence
# --------------------------------------------------------------------------------------
PRESETS: dict[str, dict] = {
    "Nominal 100 Mbps / 1 km": dict(
        design="B", L_km=1.0, T_amb_C=25.0, I_drive_mA=3.0, mod_depth=2.0,
        age_years=0.0, R_bend_mm=30.0, N_turns=1, n_splices=2, splice_dx_um=2.0,
        splice_dtheta_deg=0.2, conn_tolerance=1.0, conn_contam_dB=0.0,
        fault_mode="healthy", ambient_light_uW=0.0, emi_index=0.0, ffe_taps=0,
        V_rev_V=5.0, Rf_kohm=4.99, B_TIA_MHz=218.0,
    ),
    "Tight Macrobend Stress": dict(
        design="B", R_bend_mm=2.2, N_turns=5, z_bend_m=420.0, fault_mode="healthy",
        conn_contam_dB=0.0, ffe_taps=0,
    ),
    "Misaligned Splice": dict(
        design="B", n_splices=2, splice_dx_um=9.0, splice_dtheta_deg=1.5,
        index_gel=False, fault_mode="healthy", ffe_taps=0,
    ),
    "Fiber Cut at 600 m": dict(
        design="B", fault_mode="cut", z_cut_m=600.0, R_bend_mm=30.0, N_turns=1,
        ffe_taps=0,
    ),
    "High-Temp 75C + 10yr Aging": dict(
        design="B", T_amb_C=75.0, age_years=10.0, fault_mode="healthy",
        R_bend_mm=30.0, N_turns=1, ffe_taps=0,
    ),
    "Task 9 Upgraded Link": dict(
        design="B", T_amb_C=25.0, R_bend_mm=30.0, N_turns=1, splice_dx_um=1.0,
        conn_tolerance=0.3, conn_contam_dB=0.0, ffe_taps=5, Rf_kohm=10.0,
        fault_mode="healthy",
    ),
}


def preset_state(name: str) -> SystemState:
    """Build a full state from a named preset (unlisted fields stay at design defaults)."""
    if name not in PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}")
    base = default_state(PRESETS[name].get("design", "B"))
    return base.copy(**PRESETS[name])


# --------------------------------------------------------------------------------------
# Parameter table export (used by main.py -> outputs/parameter_table.md)
# --------------------------------------------------------------------------------------
PARAMETER_TABLE: list[dict] = [
    # system
    dict(group="System", parameter="Bit rate / line code", design="both",
         value="100 Mb/s NRZ-OOK", unit="Mb/s", source="[R3.1] Table 1"),
    dict(group="System", parameter="Bit period Tb", design="both",
         value="10", unit="ns", source="[R3.1] Table 1"),
    dict(group="System", parameter="Fibre length", design="both",
         value="1.0", unit="km", source="[R3.1] Table 1"),
    dict(group="System", parameter="Operating wavelength", design="both",
         value="850", unit="nm", source="[R3.1] Table 1"),
    dict(group="System", parameter="Target BER", design="both",
         value="1e-9 (Q = 6.0)", unit="-", source="[R3.1] Table 1"),
    dict(group="System", parameter="Total channel loss", design="both",
         value="7.6", unit="dB", source="[R6.1] Table 5"),
    # fibre
    dict(group="Fibre", parameter="Core / cladding diameter", design="both",
         value="50 / 125", unit="um", source="[R4.2] Section 4.2"),
    dict(group="Fibre", parameter="Numerical aperture", design="both",
         value="0.200 +/- 0.015", unit="-", source="[R4.2] Section 4.2"),
    dict(group="Fibre", parameter="Cabled attenuation at 850 nm", design="both",
         value="3.5", unit="dB/km", source="[R4.2], TIA-568.3-D"),
    dict(group="Fibre", parameter="Bare-fibre attenuation at 850 nm", design="both",
         value="2.3", unit="dB/km", source="[R4.2]"),
    dict(group="Fibre", parameter="Overfilled-launch modal bandwidth", design="both",
         value="1500", unit="MHz.km", source="[R4.2]"),
    dict(group="Fibre", parameter="Effective modal bandwidth", design="both",
         value="2000", unit="MHz.km", source="[R4.2]"),
    dict(group="Fibre", parameter="Material dispersion |D| at 820-850 nm", design="both",
         value="100", unit="ps/(nm.km)", source="[R3.1] Section 3"),
    dict(group="Fibre", parameter="Critical bend radius Rc = a/Delta", design="both",
         value=f"{OM3.R_critical_mm:.2f}", unit="mm", source="engineering constant"),
    # cable plant
    dict(group="Cable plant", parameter="Mated ST connector pairs", design="both",
         value="2 x 0.75", unit="dB", source="[R3.1], TIA-568.3-D"),
    dict(group="Cable plant", parameter="Fusion splices", design="both",
         value="2 x 0.30", unit="dB", source="[R3.1], TIA-568.3-D"),
    dict(group="Cable plant", parameter="Ageing allowance", design="both",
         value="1.0", unit="dB", source="[R3.1] Section 3"),
    dict(group="Cable plant", parameter="Repair-splice allowance", design="both",
         value="2 x 0.30", unit="dB", source="[R3.1] Section 3"),
    dict(group="Cable plant", parameter="Bend / temperature allowance", design="both",
         value="0.4", unit="dB", source="[R3.1] Section 3"),
    # Design A
    dict(group="Design A (LED)", parameter="Peak wavelength", design="A",
         value="820 (792-865)", unit="nm", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Coupled power into 50/125", design="A",
         value="-15.8 (peak, 60 mA)", unit="dBm", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Slope efficiency", design="A",
         value="0.44", unit="uW/mA", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Drive current", design="A",
         value="60 (100 max)", unit="mA", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Rise / fall time with peaking", design="A",
         value="3.0 / 3.0", unit="ns", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Spectral width FWHM", design="A",
         value="40", unit="nm", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Forward voltage at 60 mA", design="A",
         value="1.70", unit="V", source="[R4.1] Table 3"),
    dict(group="Design A (LED)", parameter="Extinction ratio", design="A",
         value="10", unit="dB", source="[R4.1] Section 4.1"),
    dict(group="Design A (LED)", parameter="Average launched power", design="A",
         value="-18.4 (worst -21.4)", unit="dBm", source="[R6.1] Table 5"),
    dict(group="Design A (LED)", parameter="Received power / sensitivity", design="A",
         value="-26.0 / -31.8", unit="dBm", source="[R6.1] Table 5, [R7.4]"),
    dict(group="Design A (LED)", parameter="Power margin", design="A",
         value="5.8 (worst 2.8)", unit="dB", source="[R6.1] Table 5"),
    dict(group="Design A (LED)", parameter="System rise time / bandwidth", design="A",
         value="7.00 / 50", unit="ns / MHz", source="[R6.2] Table 6"),
    # Design B
    dict(group="Design B (VCSEL)", parameter="Peak wavelength", design="B",
         value="850 (840-860)", unit="nm", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Coupled power", design="B",
         value="0.60 at 7 mA", unit="mW", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Slope efficiency", design="B",
         value="60", unit="uW/mA", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Threshold current", design="B",
         value="0.8 - 3.0 (mid 2.0)", unit="mA", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Bias / modulation current", design="B",
         value="3 / 9 (12 max)", unit="mA", source="[R4.1] Section 4.1"),
    dict(group="Design B (VCSEL)", parameter="Rise / fall time", design="B",
         value="90 / 120", unit="ps", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Spectral width FWHM", design="B",
         value="0.85", unit="nm", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Forward voltage at 9 mA", design="B",
         value="1.94 (Rs 35 ohm)", unit="V", source="[R4.5] Section 4.5"),
    dict(group="Design B (VCSEL)", parameter="Temperature coefficient", design="B",
         value="-0.5", unit="%/C", source="[R4.1] Table 3"),
    dict(group="Design B (VCSEL)", parameter="Relative intensity noise", design="B",
         value="-123", unit="dB/Hz", source="[R9.11] Section 9.11"),
    dict(group="Design B (VCSEL)", parameter="Extinction ratio", design="B",
         value="8.45 (ER = 7)", unit="dB", source="[R4.1] Section 4.1"),
    dict(group="Design B (VCSEL)", parameter="Average launched power", design="B",
         value="-6.2 (worst -10.4)", unit="dBm", source="[R6.1] Table 5"),
    dict(group="Design B (VCSEL)", parameter="Received power / sensitivity", design="B",
         value="-13.8 / -32.0", unit="dBm", source="[R6.1] Table 5, [R7.4]"),
    dict(group="Design B (VCSEL)", parameter="Power margin", design="B",
         value="18.2 (worst 14.0)", unit="dB", source="[R6.1] Table 5"),
    dict(group="Design B (VCSEL)", parameter="System rise time / bandwidth", design="B",
         value="5.12 / 68", unit="ns / MHz", source="[R6.2] Table 6"),
    # receiver
    dict(group="Receiver", parameter="Responsivity at 850 nm", design="both",
         value="0.45 (0.55 typ)", unit="A/W", source="[R4.3] Section 4.3"),
    dict(group="Receiver", parameter="Dark current", design="both",
         value="0.1 typ / 5 max", unit="nA", source="[R4.3] Section 4.3"),
    dict(group="Receiver", parameter="PIN capacitance at 5 V", design="both",
         value="1.5 typ / 2.0 max", unit="pF", source="[R4.3] Section 4.3"),
    dict(group="Receiver", parameter="PIN rise time", design="both",
         value="2.0", unit="ns", source="[R4.3] Section 4.3"),
    dict(group="Receiver", parameter="TIA gain-bandwidth / A0 / en", design="both",
         value="5.5 GHz / 75 dB / 2.5", unit="- / - / nV/rtHz", source="[R4.4] Section 4.4"),
    dict(group="Receiver", parameter="Feedback network", design="both",
         value="Rf 4.99 kohm, Cf 0.2 pF, CT 3.3 pF", unit="-", source="[R4.4] Section 4.4"),
    dict(group="Receiver", parameter="TIA bandwidth", design="both",
         value="218 (model) / 220 (SPICE)", unit="MHz", source="[R4.4], Table 13"),
    dict(group="Receiver", parameter="Bessel filter", design="both",
         value="4th order, 80", unit="MHz", source="[R4.6] Section 4.6"),
    dict(group="Receiver", parameter="Receiver bandwidth / noise bandwidth", design="both",
         value="78.6 / 81.5", unit="MHz", source="[R7.3] Section 7.3"),
    dict(group="Receiver", parameter="Total input-referred noise", design="both",
         value="35.6 (thermal 16.5, amp 31.6, dark 0.36)", unit="nA", source="[R7.3] Section 7.3"),
    dict(group="Receiver", parameter="Sensitivity at BER 1e-9", design="both",
         value="-32.0 (B) / -31.8 (A)", unit="dBm", source="[R7.4] Section 7.4"),
]


def parameter_table_markdown() -> str:
    """Render PARAMETER_TABLE as a markdown table."""
    lines = [
        "| Group | Parameter | Design | Value | Unit | Source |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for row in PARAMETER_TABLE:
        lines.append(
            f"| {row['group']} | {row['parameter']} | {row['design']} | "
            f"{row['value']} | {row['unit']} | {row['source']} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    print(f"Design A: {DESIGN_A.label}")
    print(f"Design B: {DESIGN_B.label}")
    print(f"Fibre: {OM3.name}, n2 = {OM3.n2:.4f}, Delta = {OM3.delta * 100:.3f} %, "
          f"Rc = {OM3.R_critical_mm:.2f} mm")
    print(f"Default state (B): {default_state('B')}")
    print(f"Presets: {sorted(PRESETS)}")
    print(parameter_table_markdown()[:600])
