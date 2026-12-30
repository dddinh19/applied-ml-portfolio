"""Run the complete batch. All disk I/O is explicit. No work occurs on import."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from . import __version__
from .analysis import analyze_sweeps
from .evaluation import evaluate_screening
from .measurements import (HZB_SHA256, KEYS, OUTDOOR_CSV, PAIR,
                           build_measurement_table, read_batch)
from .performance import METRICS, build_performance_table
from .screening import Rules, assess
from .validation import (validate_measurement_counts, validate_measurement_coverage,
                         validate_scan_pairs)

# Keep the functions used in the interactive exercises importable here.
__all__ = ["run_pipeline", "build_measurement_table", "build_performance_table",
           "validate_scan_pairs", "validate_measurement_counts", "validate_measurement_coverage"]


def run_pipeline(input_path=OUTDOOR_CSV, output_dir="reports", *, irradiance=None,
                 expected_points=None, rules=None, image_manifest=None, demo=False,
                 labels=None, false_positive_cost=1.0, false_negative_cost=1.0):
    """Use the known outdoor protocol only for a byte-exact copy of the bundled file."""
    from math import isfinite
    from .report import write_report
    source, out = Path(input_path), Path(output_dir)
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    bundled = digest == HZB_SHA256
    origin = "provided" if irradiance is not None else ("HZB nominal 1 sun" if bundled else "unknown")
    if bundled:
        if irradiance is None:
            irradiance = 100.0
        if expected_points is None:
            expected_points = 141
    if irradiance is not None and (not isfinite(irradiance) or irradiance <= 0):
        raise ValueError("Irradiance must be positive and finite")
    if expected_points is not None and (not isinstance(expected_points, int) or expected_points <= 0):
        raise ValueError("Expected points must be a positive integer")
    rules = rules or Rules()
    batches, rejected = read_batch(source)
    # Prevent collisions with input paths even when running in the input directory.
    protected = {Path(x).resolve() for x in [source, labels, image_manifest] if x is not None}
    names = ["rejected.csv", "measurements.csv", "quality.csv", "performance.csv",
             "scans.csv", "pairs.csv", "trends.csv", "summary.json", "SolarLab.html",
             "images.csv"]
    if protected.intersection((out / name).resolve() for name in names):
        raise ValueError("Choose a separate output path to protect the input files")
    out.mkdir(parents=True, exist_ok=True)
    if batches.empty:
        rejected.to_csv(out / "rejected.csv", index=False)
        raise ValueError("No usable scan records. See rejected.csv. No new report generated.")

    points = build_measurement_table(batches)
    scans, pairs, traces = analyze_sweeps(points, expected_points, irradiance)
    images = None
    if image_manifest:
        from .imaging import analyze_images
        images = analyze_images(image_manifest, out / "images")
        images["matched_electrical"] = images.set_index(PAIR).index.isin(pairs.set_index(PAIR).index)
    if demo:
        from .imaging import run_demo
        run_demo(out / "image_demo")

    table = assess(scans, pairs, rules, images)
    counts = table.decision.value_counts()
    summary = dict(version=__version__, input=source.name, sha256=digest, hzb_dataset=bundled,
                   irradiance_mW_cm2=irradiance, irradiance_source=origin,
                   expected_points=expected_points, n_points=len(points), n_scans=len(table),
                   n_cells=int(table.cell_id.nunique()), n_dates=int(table.meas_time.nunique()),
                   n_rejected=len(rejected), n_complete_pairs=int(pairs.pair_complete.sum()),
                   n_compared_pairs=int(pairs.HI_vs_FOR_percent.notna().sum()),
                   n_pairs=len(pairs), n_fits=int(table.fit_status.eq("ok").sum()),
                   n_image_sets=0 if images is None else len(images),
                   n_matched_images=0 if images is None else int(images.matched_electrical.sum()),
                   image_demo=demo, thresholds=asdict(rules),
                   decisions={k: int(counts.get(k, 0)) for k in ("PASS", "REVIEW", "FAIL")})
    if labels:
        summary["evaluation"] = evaluate_screening(table, labels, false_positive_cost, false_negative_cost)
    quality = KEYS + ["n_points", "count_valid", "n_voltages", "has_duplicate_voltage",
                      "stored_order", "order_matches_label", "v_min", "v_max", "j_min", "j_max",
                      "v_covers_zero", "j_covers_zero", "coverage_valid", "error"]
    trend = KEYS + ["baseline_meas_time", "Pmax_mW_cm2", "pmax_change_pct",
                    "ff_change_pp", "voc_change_mV", "jsc_change_pct"]
    tables = {"measurements": traces, "rejected": rejected, "quality": table[quality],
              "performance": table[KEYS + METRICS + ["PCE_pct", "Pmax_interp_mW_cm2", "error"]],
              "scans": table, "pairs": pairs, "trends": table[trend].sort_values(KEYS)}
    if images is not None:
        tables["images"] = images
    for name, data in tables.items():
        data.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    write_report(out, table, traces, pairs, rejected, summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Screen HZB-format photovoltaic scans.")
    parser.add_argument("--input", type=Path, default=OUTDOOR_CSV)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--irradiance", type=float, help="Incident power density in mW/cm²")
    parser.add_argument("--expected-points", type=int)
    parser.add_argument("--rules", type=Path, help="JSON with optional review thresholds")
    parser.add_argument("--images", type=Path, help="Matched PL/EL manifest CSV")
    parser.add_argument("--demo-images", action="store_true", help="Separate synthetic PL/EL example")
    parser.add_argument("--labels", type=Path, help="Independent scan labels CSV")
    parser.add_argument("--fp-cost", type=float, default=1.0)
    parser.add_argument("--fn-cost", type=float, default=1.0)
    args = parser.parse_args()
    try:
        rules = Rules(**json.loads(args.rules.read_text(encoding="utf-8"))) if args.rules else Rules()
        summary = run_pipeline(args.input, args.output, rules=rules, irradiance=args.irradiance,
                               expected_points=args.expected_points, image_manifest=args.images,
                               demo=args.demo_images, labels=args.labels,
                               false_positive_cost=args.fp_cost, false_negative_cost=args.fn_cost)
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{summary['n_scans']} scans, {summary['n_rejected']} rejected records, "
          f"{summary['n_compared_pairs']} pairs compared. {summary['decisions']}")
    print((args.output / "SolarLab.html").resolve())


if __name__ == "__main__":
    main()
