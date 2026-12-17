"""Configuration for the small etch benchmark."""

from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class FabConfig(BaseModel):
    """Fixed route, equipment and calibrated toy process constants."""

    model_config = ConfigDict(extra="forbid")
    chambers: list[str] = Field(min_length=3)
    gauges: tuple[str, str]
    lots: int = Field(gt=0)
    lot_size: int = Field(ge=3)
    lot_interval_s: int = Field(gt=0)
    target_depth_nm: float = Field(gt=0)
    nominal_rate_nm_s: float = Field(gt=0)
    etch_cap_s: float = Field(gt=0)
    rate_noise: float = Field(ge=0, lt=0.1)
    gauge_noise_nm: float = Field(gt=0)
    baseline_points: int = Field(ge=30)
    report_delay_s: int = Field(ge=0)
    repeat_delay_s: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_equipment(self) -> Self:
        """Require unique equipment and enough wafers to sample each chamber."""
        if len(set(self.chambers)) != len(self.chambers) or len(set(self.gauges)) != 2:
            raise ValueError("Equipment identifiers must be unique within each equipment type")
        if self.lot_size < len(self.chambers):
            raise ValueError("A lot must have at least one wafer per chamber")
        return self


class Scenario(BaseModel):
    """Evaluator-only fault knobs and trigger selection."""

    model_config = ConfigDict(extra="forbid")
    name: str
    seed: int = Field(ge=0)
    kind: Literal["seasoning", "gauge", "clean"]
    entity: str | None = None
    onset_lot: int = Field(ge=0)
    magnitude: float = Field(default=0, ge=0)
    trigger: Literal["duration", "timeout", "etch_depth_nm"]


class Benchmark(BaseModel):
    """Private list of cases and parameters."""

    cases: list[Scenario]


def load_fab(path: Path) -> FabConfig:
    """Read and validate the fab settings."""
    return FabConfig.model_validate(yaml.safe_load(path.read_text()))


def load_benchmark(path: Path) -> Benchmark:
    """Read and validate the evaluator settings."""
    return Benchmark.model_validate(yaml.safe_load(path.read_text()))
