"""Deterministic, lot-aware statistics for published observations."""

from collections import defaultdict
from math import comb
from typing import Any

import numpy as np


def matched_commonality(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Estimate factor enrichment on matched lots and report a sign-test FDR."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[row["factor"], row["value"]].append(row)
    output = []
    for (factor, value), cohort in groups.items():
        by_lot: dict[str, list[float]] = defaultdict(list)
        for row in cohort:
            by_lot[row["lot_id"]].append(
                row["bad_hits"] / row["bad_total"] - row["good_hits"] / row["good_total"]
            )
        differences = [float(np.mean(values)) for values in by_lot.values()]
        positive = sum(x > 0 for x in differences)
        negative = sum(x < 0 for x in differences)
        n = positive + negative
        p = min(1.0, 2 * sum(comb(n, i) / 2**n for i in range(min(positive, negative) + 1)))
        bad = sum(row["bad_hits"] for row in cohort)
        good = sum(row["good_hits"] for row in cohort)
        bad_total = sum(row["bad_total"] for row in cohort)
        good_total = sum(row["good_total"] for row in cohort)
        rng = np.random.default_rng(42)
        bounds = np.quantile(
            rng.choice(differences, (1000, len(differences)), replace=True).mean(axis=1), [0.025, 0.975]
        )
        output.append({
            "factor": factor, "value": value, "matched_lots": len(differences),
            "bad_wafers": bad_total, "good_wafers": good_total,
            "bad_rate": bad / bad_total, "good_rate": good / good_total,
            "lift": (bad / bad_total) / (good / good_total) if good else None,
            "difference": float(np.mean(differences)),
            "difference_interval_95": bounds.tolist(),
            "p_value": p,
            "support": "eligible" if len(differences) >= 3 else "insufficient",
        })
    ordered = sorted(output, key=lambda row: row["p_value"])
    previous = 1.0
    for rank in range(len(ordered), 0, -1):
        row = ordered[rank - 1]
        previous = min(previous, row["p_value"] * len(ordered) / rank)
        row["fdr"] = previous
    return sorted(output, key=lambda row: (-row["difference"], row["factor"], row["value"]))


def distribution_shift(reference: list[float], recent: list[float]) -> dict[str, float]:
    """Compute KS distance and smoothed PSI using quantile bins on clean history."""
    a, b = np.asarray(reference), np.asarray(recent)
    grid = np.sort(np.concatenate((a, b)))
    ks = np.max(np.abs(
        np.searchsorted(np.sort(a), grid, side="right") / len(a)
        - np.searchsorted(np.sort(b), grid, side="right") / len(b)
    ))
    edges = np.concatenate(([-np.inf], np.unique(np.quantile(a, np.arange(.1, 1, .1))), [np.inf]))
    ac, bc = np.histogram(a, edges)[0] + .5, np.histogram(b, edges)[0] + .5
    ap, bp = ac / ac.sum(), bc / bc.sum()
    return {"ks": float(ks), "psi": float(np.sum((bp - ap) * np.log(bp / ap)))}
