"""Scan shape and direction-dependent differences for positive-output J–V data.

Voltages use V and current densities use mA/cm². Local slopes are in
mA/(cm² V), area-normalized resistances in Ω cm². The flags help prioritize
inspection. Neither an S-shaped curve nor hysteresis identifies its cause.
"""

import numpy as np
import pandas as pd

SC_WINDOWS_MV = (20, 30, 40, 50, 100)
KINK_WINDOWS_MV = (20, 30, 40, 50)
STEP_V = 0.05
ATOL_V = 1e-10


def _ordered(curve):
    """Sort voltage and current together without inferring the scan direction."""
    v = curve["voltage_V"].to_numpy(dtype=float)
    j = curve["j_out_mA_cm2"].to_numpy(dtype=float)
    if v.size < 2 or not (np.isfinite(v).all() and np.isfinite(j).all()):
        raise ValueError("Need at least two finite J–V samples.")
    order = np.argsort(v)
    if np.any(np.diff(v[order]) == 0):
        raise ValueError("Repeated voltages require review before curve comparison.")
    return v[order], j[order]


def _slope(v, j, center, width):
    """Least-squares line in a voltage window, using measured samples only."""
    start = np.searchsorted(v, center - width - ATOL_V)
    stop = np.searchsorted(v, center + width + ATOL_V, side="right")
    if stop - start < 3:
        return np.nan
    x, y = v[start:stop], j[start:stop]
    if np.ptp(y) == 0:
        return 0.0
    dx = x - x.mean()
    return float((dx @ (y - y.mean())) / (dx @ dx))


def _recovery(v, j, voc, width):
    """Find the strongest flattening between descending slopes 50 mV apart."""
    # Test centers on the measured voltage grid. The second center is offset
    # in volts, even if the grid spacing differs from the HZB 10 mV spacing.
    left = max(0.7 * voc, v[0] + width)
    right = min(voc, v[-1] - width) - STEP_V
    centers = v[(v >= left - ATOL_V) & (v <= right + ATOL_V)]
    best = (np.nan, np.nan)
    for center in centers:
        m1 = _slope(v, j, center, width)
        m2 = _slope(v, j, center + STEP_V, width)
        if m1 < 0 and m2 < 0:
            delta = m2 - m1
            # Ignore roundoff on an exactly linear trace.
            if np.isclose(m1, m2, rtol=1e-10, atol=1e-10):
                delta = 0.0
            if np.isnan(best[0]) or delta > best[0]:
                best = (delta, float(center))
    return best


def scan_diagnostics(curve, metrics):
    """Screen one scan for low-voltage slope and slope recovery near Voc.

    Vmp/Voc × Jmp/Jsc gives the fractional fill factor. Local apparent
    resistance can include diode and series effects as well as leakage.
    A nonnegative slope has no positive resistance estimate here. An S-kink
    candidate requires some recovery in at least two different windows.
    Check s_kink_tested before interpreting a negative screen on sparse data.
    """
    v, j = _ordered(curve)
    voc, jsc = metrics["Voc_V"], metrics["Jsc_mA_cm2"]
    if not (np.isfinite(voc) and voc > 0 and np.isfinite(jsc) and jsc > 0):
        raise ValueError("Shape analysis requires positive finite Voc and Jsc.")
    result = {
        "Vmp_over_Voc": float(metrics["Vmp_V"] / voc),
        "Jmp_over_Jsc": float(metrics["Jmp_mA_cm2"] / jsc),
    }
    nonnegative = 0
    for mv in SC_WINDOWS_MV:
        slope = _slope(v, j, 0.0, mv / 1000)
        result[f"m_sc_{mv}mV"] = slope
        if mv != 50:  # The 50 mV reference is reported in resistance.py.
            result[f"r_app_sc_{mv}mV"] = -1000 / slope if slope < 0 else np.nan
        nonnegative += int(slope >= 0)
    result["n_nonnegative_slopes"] = nonnegative

    tested = hits = 0
    for mv in KINK_WINDOWS_MV:
        delta, start = _recovery(v, j, voc, mv / 1000)
        result[f"max_delta_m_{mv}mV"] = delta
        result[f"recovery_start_V_{mv}mV"] = start
        tested += int(np.isfinite(delta))
        hits += int(delta > 0)
    result["s_kink_tested"] = tested
    result["s_kink_windows"] = hits
    result["s_kink_candidate"] = hits >= 2
    return result


def _align(forward, reverse):
    vf, jf = _ordered(forward)
    vr, jr = _ordered(reverse)
    same = np.array_equal(vf, vr)
    lower, upper = max(vf[0], vr[0], 0.0), min(vf[-1], vr[-1])
    grid = vf if same else np.union1d(vf, vr)
    grid = grid[(grid >= lower) & (grid <= upper)]
    f = np.interp(grid, vf, jf)
    r = np.interp(grid, vr, jr)
    keep = (f >= 0) & (r >= 0)
    grid, f, r = grid[keep], f[keep], r[keep]
    return pd.DataFrame({
        "voltage_V": grid,
        "j_out_mA_cm2_for": f,
        "j_out_mA_cm2_rev": r,
        "delta_j": r - f,
        "delta_p": grid * (r - f),
    }), same


def aligned_output(forward, reverse):
    """Return ΔJ and Δp (REV minus FOR) where both scans deliver output.

    On different grids, use the union of sample voltages inside the common
    range. Linearly interpolate only between measured neighbors.
    """
    return _align(forward, reverse)[0]


def compare_scans(forward, reverse, forward_metrics, reverse_metrics):
    """Compare the pair at common voltages and the two separate peak powers.

    HI is relative to forward Pmax and expressed in percent. Both Pmax values
    must use the same convention (sampled or interpolated). Peak powers can
    occur at different voltages. Unusable pairs have missing statistics.
    """
    result = {
        "n_common_output": 0,
        "v_at_max_abs_dj_V": np.nan,
        "dj_at_max_abs_mA_cm2": np.nan,
        "max_abs_dj_mA_cm2": np.nan,
        "delta_pmax_mW_cm2": np.nan,
        "HI_vs_FOR_percent": np.nan,
    }
    if forward is None or reverse is None:
        result["pair_status"] = "missing_FOR" if forward is None else "missing_REV"
        return result
    try:
        pair, same = _align(forward, reverse)
    except ValueError:
        return {**result, "pair_status": "invalid_samples"}
    result["n_common_output"] = len(pair)
    if len(pair) < 2:
        return {**result, "pair_status": "insufficient_overlap"}
    pf, pr = forward_metrics["Pmax_mW_cm2"], reverse_metrics["Pmax_mW_cm2"]
    if not (np.isfinite(pf) and pf > 0 and np.isfinite(pr) and pr > 0):
        return {**result, "pair_status": "check_power"}
    peak = pair.loc[pair["delta_j"].abs().idxmax()]
    return {
        "pair_status": "paired" if same else "interpolated",
        "n_common_output": len(pair),
        "v_at_max_abs_dj_V": float(peak["voltage_V"]),
        "dj_at_max_abs_mA_cm2": float(peak["delta_j"]),
        "max_abs_dj_mA_cm2": float(abs(peak["delta_j"])),
        "delta_pmax_mW_cm2": float(pr - pf),
        "HI_vs_FOR_percent": float(100 * (pr / pf - 1)),
    }
