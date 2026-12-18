"""Reduced-order wafer physics for the eight-step route."""

from dataclasses import dataclass, field
from math import erf, exp, sqrt

from fabx.sim.physics import etch
from fabx.sim.route_config import Fault, RouteFab, RouteStep


@dataclass
class WaferState:
    cd: float = 45
    depth: float = 100
    edge_delta: float = 0
    deposition: float = 240
    post_cmp: float = 145
    defect_multiplier: float = 1


@dataclass(frozen=True)
class Outcome:
    seconds: float
    cleared: bool = True
    values: dict[str, float] = field(default_factory=dict)
    channels: dict[str, float] = field(default_factory=dict)


def process(
    fab: RouteFab,
    step: RouteStep,
    state: WaferState,
    fault: Fault,
    magnitude: float,
    noise: float,
    wear: float,
) -> Outcome:
    """Update latent state using common noise draws for faulted and nominal wafers."""
    constants = fab.process
    values: dict[str, float] = {}
    channels: dict[str, float] = {}
    duration, cleared = step.seconds, True
    if step.kind == "LITHO":
        state.cd = fab.cd_nm * (1 + noise)
        values["gate_cd_nm"] = state.cd
    elif step.kind == "ETCH":
        rf = constants.etch_rf_w * (1 + magnitude if fault == "recipe_change_error" else 1)
        loss = magnitude if fault in {"chamber_seasoning_drift", "post_pm_chamber_mismatch"} else 0
        rate = (
            fab.etch_rate_nm_s
            * (rf / constants.etch_rf_w) ** constants.etch_rf_exponent
            * (1 - loss)
            * (1 + noise)
        )
        outcome = etch(rate, fab.etch_target_nm, step.seconds)
        duration, cleared = outcome.duration_s, outcome.cleared
        state.depth = outcome.depth_nm
        state.edge_delta = constants.etch_edge_wear_nm * wear + (
            magnitude if fault == "focus_ring_wear" else 0
        )
        values.update(etch_depth_nm=state.depth, edge_delta_nm=state.edge_delta)
        channels.update(
            rf_fwd_w=rf,
            rf_refl_w=constants.etch_reflected_w + state.edge_delta,
            pressure_mtorr=constants.etch_pressure_mtorr,
            oes_endpoint_au=constants.optical_flatline_au if fault == "sensor_fault" else 1,
        )
    elif step.kind == "CVD":
        temperature = fab.cvd_temperature_k * (1 + noise / constants.temperature_noise_divisor)
        scale = exp(fab.cvd_activation_k * (1 / fab.cvd_temperature_k - 1 / temperature))
        flow = 1 - magnitude if fault == "mfc_drift" else 1.0
        state.deposition = fab.cvd_thickness_nm * scale * flow * (1 + noise)
        state.defect_multiplier = 1 + magnitude if fault == "particle_contamination" else 1
        values.update(film_thickness_nm=state.deposition, particle_count=state.defect_multiplier)
        channels.update(
            heater_temp_k=temperature,
            precursor_flow=1,
            particle_count=state.defect_multiplier,
        )
    elif step.kind == "CMP":
        preston = max(
            constants.cmp_min_removal_fraction,
            1
            - constants.cmp_pad_wear_fraction * wear
            - (magnitude if fault == "pad_glazing" else 0),
        )
        removal = fab.cmp_removal_nm * preston * (1 + noise)
        state.post_cmp = state.deposition - removal
        values.update(post_cmp_nm=state.post_cmp, removal_nm=removal)
        channels.update(
            down_force_n=constants.cmp_force_n,
            platen_rpm=constants.cmp_platen_rpm,
            motor_current_a=constants.cmp_current_a * preston,
        )
    return Outcome(duration, cleared, values, channels)


def yield_probabilities(fab: RouteFab, state: WaferState) -> tuple[float, float]:
    """Return parametric pass and conditional defect pass probabilities."""
    constants = fab.process
    residuals = (
        (state.cd - fab.cd_nm) / constants.yield_cd_spec_nm,
        (state.depth - fab.etch_target_nm) / constants.yield_depth_spec_nm,
        state.edge_delta / constants.yield_edge_spec_nm,
        (state.post_cmp - (fab.cvd_thickness_nm - fab.cmp_removal_nm))
        / constants.yield_cmp_spec_nm,
    )
    parametric = exp(-constants.yield_parametric_scale * sum(value * value for value in residuals))
    # Smooth the nominal and shifted wafer probabilities at the spec edge.
    parametric *= 0.5 * (1 + erf((3 - max(map(abs, residuals))) / sqrt(2)))
    density = fab.defect_density * state.defect_multiplier
    defect = (1 + density * fab.die_area / fab.clustering) ** (-fab.clustering)
    return parametric, defect


def measurement_limits(fab: RouteFab) -> dict[str, tuple[float, float]]:
    """Nominal metric values and finite independent baseline spread estimates."""
    return {
        "gate_cd_nm": (fab.cd_nm, 0.35),
        "etch_depth_nm": (fab.etch_target_nm, 0.65),
        "edge_delta_nm": (0.15, 0.35),
        "film_thickness_nm": (fab.cvd_thickness_nm, 1.3),
        "particle_count": (1, 0.35),
        "post_cmp_nm": (fab.cvd_thickness_nm - fab.cmp_removal_nm + 1, 1.7),
        "removal_nm": (fab.cmp_removal_nm - 1, 1.1),
    }


def expected_wear_offset(fab: RouteFab, metric: str, wear: float) -> float:
    """Predict the nominal consumable-age offset from the maintenance/usage model."""
    if metric == "edge_delta_nm":
        return fab.process.etch_edge_wear_nm * wear
    removal_loss = fab.cmp_removal_nm * fab.process.cmp_pad_wear_fraction * wear
    if metric == "removal_nm":
        return -removal_loss
    if metric == "post_cmp_nm":
        return removal_loss
    return 0.0
