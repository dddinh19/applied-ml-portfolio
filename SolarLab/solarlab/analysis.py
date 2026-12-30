"""Combine scan-level and pair-level evidence without discarding bad curves."""
import numpy as np
import pandas as pd

from .diagnostics import compare_scans, scan_diagnostics
from .measurements import KEYS, PAIR
from .performance import METRICS, extract_performance_metrics, interpolated_mpp
from .resistance import RESISTANCE_FIELDS, analyze_resistance, predict_current
from .validation import scan_quality, validate_scan_pairs


def analyze_sweeps(points, expected_points, irradiance):
    """Return per-scan metrics, FOR/REV comparisons and point-wise fit residuals."""
    quality = scan_quality(points, expected_points)
    curves = {key: group for key, group in points.groupby(KEYS, sort=False)}
    rows, traces = [], []
    for row in quality.to_dict("records"):
        key = tuple(row[k] for k in KEYS)
        curve = curves[key]
        record = {**row, "error": "", "fit_status": "skipped", "PCE_pct": np.nan}
        predicted = np.full(len(curve), np.nan)
        try:
            if row["has_duplicate_voltage"]:
                raise ValueError("Repeated voltage")
            if not row["coverage_valid"]:
                raise ValueError("Missing zero coverage in V or J")
            record.update(extract_performance_metrics(curve, irradiance))
        except ValueError as exc:
            record["error"] = str(exc)
        else:
            record.update(interpolated_mpp(curve))
            record.update(scan_diagnostics(curve, record))
            record.update(analyze_resistance(curve, record["Voc_V"]))
            if np.isfinite(record["rs_ohm_cm2"]):
                predicted = predict_current(curve.voltage_V, record)
        rows.append(record)
        traces.append(curve.assign(j_fit_mA_cm2=predicted,
                                   residual_mA_cm2=curve.j_out_mA_cm2 - predicted))

    scans = pd.DataFrame(rows)
    # Preserve a useful output schema even when all input scans fail.
    for name in (*METRICS, *RESISTANCE_FIELDS, "s_kink_candidate", "s_kink_tested",
                 "Pmax_interp_mW_cm2", "Vmp_interp_V", "Jmp_interp_mA_cm2"):
        if name not in scans:
            scans[name] = np.nan
    by_key = scans.set_index(KEYS).to_dict("index")
    pairs = []
    for pair in validate_scan_pairs(points).to_dict("records"):
        base = tuple(pair[k] for k in PAIR)
        f, r = (*base, "FOR"), (*base, "REV")
        result = compare_scans(curves.get(f), curves.get(r), by_key.get(f), by_key.get(r))
        pairs.append({**pair, **result})
    return scans, pd.DataFrame(pairs), pd.concat(traces, ignore_index=True)


def add_baselines(scans):
    """Compare each eligible measurement with the first usable scan of that direction."""
    groups = ["cell_id", "scan"]
    cols = ["meas_time", "Pmax_mW_cm2", "FF", "Voc_V", "Jsc_mA_cm2"]
    reference = (scans.loc[scans.error.eq(""), groups + cols]
                 .sort_values("meas_time").drop_duplicates(groups)
                 .rename(columns={c: "baseline_" + c for c in cols}))
    out = scans.merge(reference, on=groups, how="left", validate="many_to_one")
    out["pmax_change_pct"] = 100 * (out.Pmax_mW_cm2 / out.baseline_Pmax_mW_cm2 - 1)
    out["ff_change_pp"] = 100 * (out.FF - out.baseline_FF)
    out["voc_change_mV"] = 1000 * (out.Voc_V - out.baseline_Voc_V)
    out["jsc_change_pct"] = 100 * (out.Jsc_mA_cm2 / out.baseline_Jsc_mA_cm2 - 1)
    return out
