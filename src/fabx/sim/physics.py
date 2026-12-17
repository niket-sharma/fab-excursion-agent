"""Etch endpoint control and clearance."""

from dataclasses import dataclass


@dataclass(frozen=True)
class EtchOutcome:
    """Realized main phase and center depth."""

    duration_s: float
    depth_nm: float
    cleared: bool


def etch(rate_nm_s: float, target_nm: float, cap_s: float) -> EtchOutcome:
    """Compute the result of running at a constant rate until clearance or timeout."""
    clearance_s = target_nm / rate_nm_s
    duration_s = min(clearance_s, cap_s)
    return EtchOutcome(duration_s, min(target_nm, rate_nm_s * duration_s), clearance_s <= cap_s)
