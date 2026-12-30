"""Explainable review rules. Thresholds are adjustable teaching examples."""
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .analysis import add_baselines
from .evaluation import rank_anomalies
from .measurements import PAIR


@dataclass(frozen=True)
class Rules:
    min_ff: float = 0.70
    min_r_sc: float = 600.0
    max_abs_hi_pct: float = 3.0
    max_power_loss_pct: float = 15.0
    max_rmse: float = 0.5

    def __post_init__(self):
        for name, v in asdict(self).items():
            if type(v) not in (int, float) or not np.isfinite(v) or v < 0:
                raise ValueError(f"Invalid setting: {name}")
        if self.min_ff > 1 or self.max_power_loss_pct > 100:
            raise ValueError("Use fraction for min_ff and percent for max_power_loss_pct")


def _screen(row, limits):
    if row.error:
        return "FAIL", row.error, "Check raw data and repeat the measurement."
    observations = []

    def flag(condition, reason, check):
        if condition:
            observations.append((reason, check))

    flag(row.count_valid is not None and not row.count_valid, "unexpected point count",
         "Check the programmed voltage grid.")
    flag(not row.order_matches_label, "storage order differs from scan label",
         "Confirm scan direction in the instrument log.")
    flag(row.pair_status not in ("paired", "interpolated"), row.pair_status,
         "Obtain both directions for hysteresis.")
    flag(abs(row.HI_vs_FOR_percent) > limits.max_abs_hi_pct, "large hysteresis",
         "Repeat both directions with controlled dwell time.")
    flag(row.FF < limits.min_ff, "low FF", "Check voltage and current at MPP.")
    flag(row.pmax_change_pct < -limits.max_power_loss_pct, "power loss from baseline",
         "Check test conditions and repeat at matched irradiance.")
    flag(row.r_app_sc_ohm_cm2 < limits.min_r_sc, "low apparent resistance near Jsc",
         "Check leakage with dark J–V near zero.")
    flag(not np.isfinite(row.r_app_sc_ohm_cm2), "uncertain short-circuit slope",
         "Inspect voltage spacing and low-voltage noise.")
    flag(row.s_kink_tested < 2, "sparse knee region", "Measure more points near Voc.")
    flag(row.s_kink_candidate, "S-kink candidate",
         "Inspect local slopes and check transport or contact losses.")
    flag(row.fit_status != "ok" or row.fit_rmse_mA_cm2 > limits.max_rmse,
         "check diode fit", "Inspect residuals before interpreting fitted parameters.")
    flag(row.image_status in ("review", "invalid"), "image QC",
         "Check exposure, mask and image alignment.")
    if not observations:
        return "PASS", "", "No screening rule triggered."
    reasons, actions = zip(*observations)
    return "REVIEW", " | ".join(reasons), " ".join(actions)


def assess(scans, pairs, rules, images=None):
    pair_fields = PAIR + ["pair_complete", "pair_status", "HI_vs_FOR_percent"]
    table = add_baselines(scans).merge(pairs[pair_fields], on=PAIR, validate="many_to_one")
    if images is not None:
        table = table.merge(images, how="left", on=PAIR, validate="many_to_one")
        table["image_status"] = table["image_status"].fillna("unavailable")
    else:
        table["image_status"] = "unavailable"
    actions = [_screen(row, rules) for row in table.itertuples(index=False)]
    table[["decision", "reasons", "next_action"]] = pd.DataFrame(actions, index=table.index)
    table["anomaly_score"] = rank_anomalies(table)
    return table
