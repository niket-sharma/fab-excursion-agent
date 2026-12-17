"""Frozen Shewhart limits and Western Electric rules."""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import mean, stdev


@dataclass(frozen=True)
class Limits:
    """Control chart center and sample standard deviation."""

    center: float
    sigma: float

    @classmethod
    def fit(cls, observations: Sequence[float]) -> "Limits":
        """Fit once on clean history."""
        return cls(mean(observations), stdev(observations))

    def zscore(self, x: float) -> float:
        """Return a standardized chart observation."""
        return (x - self.center) / self.sigma


def violations(zscores: Sequence[float]) -> list[str]:
    """Return rules whose latest qualifying observation is the current point."""
    z = zscores[-1]
    sign = 1 if z > 0 else -1
    signed = [sign * x for x in zscores[-8:]]
    rules = ["WE1"] if abs(z) > 3 else []
    if len(signed) >= 3 and abs(z) > 2 and sum(x > 2 for x in signed[-3:]) >= 2:
        rules.append("WE2")
    if len(signed) >= 5 and abs(z) > 1 and sum(x > 1 for x in signed[-5:]) >= 4:
        rules.append("WE3")
    if len(signed) >= 8 and all(x > 0 for x in signed):
        rules.append("WE4")
    return rules
