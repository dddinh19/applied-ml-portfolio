"""Read HZB-style scan records once and preserve the stored sample order."""
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTDOOR_CSV = Path(__file__).resolve().parents[1] / "data" / "outdoor_jvs.csv"
HZB_SHA256 = "54916d022e850828a280c6cb72f5e0e292bbcbf5b998603e8ccaa589cac9d4e8"
PAIR = ["cell_id", "meas_time"]
KEYS = [*PAIR, "scan"]
POINTS = ["voltage_V", "j_raw_mA_cm2", "j_out_mA_cm2", "p_out_mW_cm2"]


def _samples(value, column):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{column} is not a JSON array") from exc
    data = np.asarray(value)
    if data.ndim != 1 or not data.size or data.dtype.kind not in "iuf":
        raise ValueError(f"{column} must be a nonempty array of numbers")
    if not np.isfinite(data).all():
        raise ValueError(f"{column} contains non-finite values")
    return data.astype(float)


def _vectors(voltage, current):
    v, j = _samples(voltage, "v"), _samples(current, "j")
    if len(v) != len(j):
        raise ValueError("v and j lengths differ")
    if not np.isfinite(v * j).all():
        raise ValueError("Power is not finite")
    return v, j


def read_batch(path=OUTDOOR_CSV):
    """Keep good scans and a separate audit trail for unusable input records.

    A missing column or unreadable CSV is a file error. Quarantine *all* copies
    of a duplicated key instead of guessing which measurement is genuine.
    """
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = [*KEYS, "v", "j"]
    missing = set(required) - set(raw)
    if missing or raw.empty:
        raise ValueError(f"Empty input or missing columns: {sorted(missing)}")
    for key in KEYS:
        raw[key] = raw[key].str.strip()
    raw["scan"] = raw.scan.str.upper()
    duplicates = raw.duplicated(KEYS, keep=False)
    valid, rejected = [], []
    for index, row in raw[required].iterrows():
        identity = row[KEYS].to_dict()
        try:
            if not all(identity.values()) or row.scan not in ("FOR", "REV"):
                raise ValueError("Missing identity or invalid scan direction")
            if date.fromisoformat(row.meas_time).isoformat() != row.meas_time:
                raise ValueError("Use dates in YYYY-MM-DD format")
            if duplicates[index]:
                raise ValueError("Duplicate cell/date/direction")
            v, j = _vectors(row.v, row.j)
            valid.append({**identity, "v": v.tolist(), "j": j.tolist()})
        except (TypeError, ValueError, OverflowError) as exc:
            rejected.append({"record": index + 1, **identity, "reason": str(exc)})
    return (pd.DataFrame(valid, columns=required),
            pd.DataFrame(rejected, columns=["record", *KEYS, "reason"]))


def load_outdoor_scans(path=OUTDOOR_CSV):
    """Strict entry point for interactive use. The batch runner records exclusions."""
    scans, rejected = read_batch(path)
    if len(rejected):
        first = rejected.iloc[0]
        raise ValueError(f"Record {first.record}: {first.reason} ({len(rejected)} rejected)")
    return scans


def _curve(v, j):
    v, raw = _vectors(v, j)
    # HZB records negative current during generation. Retain both conventions.
    return pd.DataFrame({
        "voltage_V": v,
        "j_raw_mA_cm2": raw,
        "j_out_mA_cm2": -raw,
        "p_out_mW_cm2": -v * raw,
    })


def select_curve(scans, cell_id, meas_time, scan):
    subset = scans.loc[(scans.cell_id == cell_id) & (scans.meas_time == meas_time)
                       & (scans.scan == scan)]
    if len(subset) != 1:
        raise ValueError(f"Expected a single {cell_id}/{meas_time}/{scan}, got {len(subset)}.")
    row = subset.iloc[0]
    return _curve(row.v, row.j)


def build_measurement_table(scans):
    """Expand one row per sweep into one row per paired voltage/current sample."""
    if scans[KEYS].isna().any(axis=None) or scans.duplicated(KEYS).any():
        raise ValueError("Missing or duplicate scan identifier")
    curves = []
    for row in scans.itertuples(index=False):
        curves.append(_curve(row.v, row.j).assign(
            cell_id=row.cell_id, meas_time=row.meas_time, scan=row.scan))
    if not curves:
        return pd.DataFrame(columns=[*KEYS, *POINTS])
    return pd.concat(curves, ignore_index=True)[[*KEYS, *POINTS]]


if __name__ == "__main__":
    print(build_measurement_table(load_outdoor_scans()).groupby(KEYS).size().unstack())
