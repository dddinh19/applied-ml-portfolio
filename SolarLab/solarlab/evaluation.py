"""Optional external evaluation and unsupervised, within-batch prioritization."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .measurements import KEYS

FEATURES = ["Voc_V", "Jsc_mA_cm2", "FF", "Vmp_V"]


def rank_anomalies(scans):
    """Mean distance to three nearest peers of the same scan direction.

    Score complete, usable rows only. This descriptive score has no cutoff
    and never changes a PASS, REVIEW or FAIL decision.
    """
    values = scans.reindex(columns=FEATURES).apply(pd.to_numeric, errors="coerce")
    x = values.to_numpy(dtype=float, na_value=np.nan)
    scores = np.full(len(scans), np.nan)
    eligible = np.isfinite(x).all(axis=1)
    if "decision" in scans:
        eligible &= scans["decision"].isin(["PASS", "REVIEW"]).to_numpy()
    for direction in ("FOR", "REV"):
        mask = eligible & scans["scan"].eq(direction).to_numpy(dtype=bool, na_value=False)
        if mask.sum() < 4:
            continue
        group = x[mask]
        q1, center, q3 = np.percentile(group, [25, 50, 75], axis=0)
        spread = q3 - q1
        # Preserve rare deviations in features with many identical readings.
        scale = np.where(spread > 0, spread, np.ptp(group, axis=0))
        z = (group - center) / np.where(scale > 0, scale, 1.0)
        distances, _ = cKDTree(z).query(z, k=4)
        scores[mask] = distances[:, 1:].mean(axis=1)  # omit one zero self-distance
    return pd.Series(scores, index=scans.index, name="anomaly_score")


def _keyed(frame, column):
    required = [*KEYS, column]
    if missing := set(required) - set(frame):
        raise ValueError(f"Missing columns in {column} table: {sorted(missing)}")
    table = frame[required].copy()
    for key in KEYS:
        table[key] = table[key].astype("string").str.strip()
    table["scan"] = table["scan"].str.upper()
    if (table[KEYS].isna().any(axis=None) or table[KEYS].eq("").any(axis=None)
            or not table["scan"].isin(["FOR", "REV"]).all()):
        raise ValueError(f"Invalid identifiers in {column} table")
    if table.duplicated(KEYS).any():
        raise ValueError(f"Duplicate identifiers in {column} table")
    return table


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def evaluate_screening(scans, labels_path, false_positive_cost=1.0, false_negative_cost=1.0):
    """Evaluate REVIEW vs PASS on independently labelled, usable scan keys only."""
    cost_fp, cost_fn = float(false_positive_cost), float(false_negative_cost)
    if not np.isfinite([cost_fp, cost_fn]).all() or min(cost_fp, cost_fn) < 0:
        raise ValueError("Expected finite nonnegative error costs")
    decisions = _keyed(scans, "decision")
    if not decisions.decision.isin(["PASS", "REVIEW", "FAIL"]).all():
        raise ValueError("Expected a PASS, REVIEW or FAIL decision for every scan")
    labels = _keyed(pd.read_csv(labels_path, dtype=str, keep_default_na=False), "needs_review")
    labels["needs_review"] = labels.needs_review.str.strip()
    if not labels.needs_review.isin(["0", "1"]).all():
        raise ValueError("needs_review must be 0 or 1 for every reference row")

    audit = decisions.merge(labels, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    excluded = audit.decision.eq("FAIL")
    matched = audit["_merge"].eq("both")
    usable = audit.loc[matched & ~excluded]
    positive = usable.needs_review.eq("1")
    predicted = usable.decision.eq("REVIEW")
    tp, fp = int((positive & predicted).sum()), int((~positive & predicted).sum())
    tn, fn = int((~positive & ~predicted).sum()), int((positive & ~predicted).sum())
    n = len(usable)
    cost = fp * cost_fp + fn * cost_fn
    if not np.isfinite(cost):
        raise ValueError("Total cost exceeds the finite numeric range")
    return {
        "n_scans": len(decisions),
        "n_labels": len(labels),
        "n_evaluated": n,
        "n_unlabelled": int((audit["_merge"].eq("left_only") & ~excluded).sum()),
        "n_labels_missing_scan": int(audit["_merge"].eq("right_only").sum()),
        "n_excluded_fail": int(excluded.sum()),
        "n_labelled_fail": int((matched & excluded).sum()),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "accuracy": _ratio(tp + tn, n),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "false_positive_cost": cost_fp,
        "false_negative_cost": cost_fn,
        "total_cost": cost if n else None,
        "cost_per_evaluated_scan": _ratio(cost, n),
    }
