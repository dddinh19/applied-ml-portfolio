"""Checks on observed rows. Absence of both directions requires an external schedule."""
import numpy as np

from .measurements import KEYS


def validate_scan_pairs(measurements):
    counts = (measurements.groupby(KEYS, sort=False).size()
              .unstack("scan", fill_value=0)
              .reindex(columns=["FOR", "REV"], fill_value=0)
              .rename_axis(columns=None).reset_index())
    counts["pair_complete"] = counts.FOR.gt(0) & counts.REV.gt(0)
    return counts


def validate_measurement_counts(measurements, expected_points=141):
    report = measurements.groupby(KEYS, sort=False).size().reset_index(name="n_points")
    report["count_valid"] = (report.n_points == expected_points
                             if expected_points is not None else None)
    return report


def validate_measurement_coverage(measurements):
    report = (measurements.groupby(KEYS, sort=False)
              .agg(v_min=("voltage_V", "min"), v_max=("voltage_V", "max"),
                   j_min=("j_out_mA_cm2", "min"), j_max=("j_out_mA_cm2", "max"))
              .reset_index())
    report["v_covers_zero"] = report.v_min.le(0) & report.v_max.ge(0)
    report["j_covers_zero"] = report.j_min.le(0) & report.j_max.ge(0)
    report["coverage_valid"] = report.v_covers_zero & report.j_covers_zero
    return report


def storage_order(voltage):
    diff = np.diff(voltage)
    if len(diff) and (diff > 0).all():
        return "ascending"
    if len(diff) and (diff < 0).all():
        return "descending"
    return "nonmonotone"


def scan_quality(points, expected_points):
    report = validate_measurement_counts(points, expected_points).merge(
        validate_measurement_coverage(points), on=KEYS, validate="one_to_one")
    order = (points.groupby(KEYS, sort=False).voltage_V
             .agg(n_voltages="nunique", stored_order=storage_order).reset_index())
    report = report.merge(order, on=KEYS, validate="one_to_one")
    report["has_duplicate_voltage"] = report.n_voltages.ne(report.n_points)
    # Storage order is an audit cue, never a reason to change the acquisition label.
    expected = report.scan.map({"FOR": "ascending", "REV": "descending"})
    report["order_matches_label"] = report.stored_order.eq(expected)
    return report
