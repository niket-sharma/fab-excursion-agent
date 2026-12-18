"""Versioned configuration for the expanded fab and frozen evaluation split."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Fault = Literal[
    "chamber_seasoning_drift",
    "focus_ring_wear",
    "mfc_drift",
    "recipe_change_error",
    "post_pm_chamber_mismatch",
    "particle_contamination",
    "pad_glazing",
    "metrology_drift",
    "sensor_fault",
    "none",
]
Equipment = Literal["ANNEAL", "LITHO", "ETCH", "CVD", "CMP", "IMPLANT", "METRO"]


class RouteStep(BaseModel):
    name: str
    kind: Equipment
    recipe: str
    chambers: list[str] = Field(min_length=1)
    seconds: float = Field(gt=0)
    channels: list[str] = Field(default_factory=list)


class ProcessConstants(BaseModel):
    model_config = ConfigDict(extra="forbid")
    etch_rf_w: float = Field(default=500, gt=0)
    etch_reflected_w: float = Field(default=4, ge=0)
    etch_pressure_mtorr: float = Field(default=25, gt=0)
    etch_rf_exponent: float = Field(default=0.55, gt=0)
    etch_edge_wear_nm: float = Field(default=0.25, ge=0)
    optical_flatline_au: float = Field(default=0.75, ge=0)
    temperature_noise_divisor: float = Field(default=4, gt=0)
    cmp_min_removal_fraction: float = Field(default=0.55, gt=0, le=1)
    cmp_pad_wear_fraction: float = Field(default=0.015, ge=0, lt=1)
    cmp_force_n: float = Field(default=320, gt=0)
    cmp_platen_rpm: float = Field(default=90, gt=0)
    cmp_current_a: float = Field(default=8, gt=0)
    yield_cd_spec_nm: float = Field(default=2, gt=0)
    yield_depth_spec_nm: float = Field(default=3, gt=0)
    yield_edge_spec_nm: float = Field(default=4, gt=0)
    yield_cmp_spec_nm: float = Field(default=12, gt=0)
    yield_parametric_scale: float = Field(default=0.16, gt=0)


class RouteFab(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: Literal[1]
    route: list[RouteStep] = Field(min_length=8, max_length=8)
    gauges: tuple[str, str]
    days: int = Field(default=30, ge=6)
    lots_per_day: float = Field(default=10, gt=0)
    wafers_per_lot: int = Field(default=25, ge=3, le=99)
    clean_days: int = Field(default=5, ge=1)
    baseline_points: int = Field(default=500, ge=30)
    queue_s: float = Field(default=2, gt=0)
    gauge_delay_s: int = Field(default=120, gt=0)
    repeat_delay_s: int = Field(default=90, gt=0)
    sort_delay_s: int = Field(default=14_400, gt=0)
    sample_interval_s: float = Field(default=1, gt=0)
    clean_rf_hours: float = Field(default=2, gt=0)
    pm_days: int = Field(default=7, ge=1)
    replacement_days: int = Field(default=21, ge=1)
    etch_target_nm: float = Field(default=100, gt=0)
    etch_rate_nm_s: float = Field(default=2, gt=0)
    cd_nm: float = Field(default=45, gt=0)
    cvd_thickness_nm: float = Field(default=240, gt=0)
    cvd_activation_k: float = Field(default=2400, gt=0)
    cvd_temperature_k: float = Field(default=660, gt=0)
    cmp_removal_nm: float = Field(default=95, gt=0)
    process_noise: float = Field(default=0.003, gt=0, lt=0.05)
    defect_density: float = Field(default=0.025, gt=0)
    die_area: float = Field(default=1, gt=0)
    clustering: float = Field(default=2, gt=0)
    dies: int = Field(default=400, gt=0)
    process: ProcessConstants = Field(default_factory=ProcessConstants)

    @model_validator(mode="after")
    def validate_route(self) -> Self:
        expected = ["ANNEAL", "LITHO", "ETCH", "CVD", "CMP", "IMPLANT", "ANNEAL", "METRO"]
        if [step.kind for step in self.route] != expected:
            raise ValueError("Expected the eight-step logic route")
        if len({step.recipe for step in self.route}) != len(self.route):
            raise ValueError("Recipe identifiers must be unique")
        if self.days <= self.clean_days or len(set(self.gauges)) != 2:
            raise ValueError("The fab needs a monitoring period and two unique gauges")
        if self.etch_target_nm >= self.etch_rate_nm_s * self.route[2].seconds:
            raise ValueError("The nominal etch must clear before the cap")
        return self


class RouteScenario(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    seed: int = Field(ge=0)
    kind: Fault
    entity: str | None
    onset_day: float = Field(ge=0)
    magnitude: float = Field(ge=0)
    trigger: str
    difficulty: Literal["easy", "medium", "hard"]
    days: int | None = Field(default=None, ge=6)
    trigger_window_hours: float = Field(default=48, gt=0)


class RouteBenchmark(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1]
    split: Literal["development", "held-out"]
    cases: list[RouteScenario] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_cases(self) -> Self:
        if len({case.seed for case in self.cases}) != len(self.cases):
            raise ValueError("Evaluation seeds must be unique within the split")
        if len({case.name for case in self.cases}) != len(self.cases):
            raise ValueError("Evaluation case names must be unique")
        return self


def load_route_fab(path: Path) -> RouteFab:
    return RouteFab.model_validate(yaml.safe_load(path.read_text()))


def load_route_benchmark(path: Path) -> RouteBenchmark:
    return RouteBenchmark.model_validate(yaml.safe_load(path.read_text()))
