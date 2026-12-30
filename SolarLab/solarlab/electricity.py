"""C1 · Compute electrical power and interpolate the maximum on an I–V curve."""

import numpy as np
import pandas as pd


def example_curves():
    """Return the two six-point teaching curves. Multiplying V by mA gives mW."""
    data = pd.DataFrame({
        "voltage_V": [0.0, 0.4, 0.6, 0.8, 0.9, 1.0],
        "cell_A_mA": [20, 19.8, 19.2, 18, 12, 0],
        "cell_B_mA": [20, 18.0, 16.0, 11, 6, 0],
    })
    for cell in ("A", "B"):
        data[f"power_{cell}_mW"] = data.voltage_V * data[f"cell_{cell}_mA"]
    return data


df = example_curves()  # Kept for the original C1–C2 exercises.


def paired_iv(v, i):
    """Return finite paired samples in increasing V order, ignoring Series labels."""
    v, i = np.asarray(v, dtype=float), np.asarray(i, dtype=float)
    if v.ndim != 1 or v.size < 2 or v.shape != i.shape:
        raise ValueError("Supply at least two paired voltage and current samples.")
    if not (np.isfinite(v).all() and np.isfinite(i).all()):
        raise ValueError("Voltage and current must be finite.")
    if np.all(np.diff(v) < 0):
        return v[::-1], i[::-1]
    if np.any(np.diff(v) <= 0):
        raise ValueError("Voltage must be strictly monotone within one sweep.")
    return v, i


def interval_maxima(v, i):
    """Return the power peak on each linear segment, including both endpoints.

    Current in mA gives power in mW. Supplying mA/cm² instead gives mW/cm²
    with the same math. The output column names follow the C1 example.
    """
    v, i = paired_iv(v, i)
    left, right = v[:-1], v[1:]
    slope = np.diff(i) / np.diff(v)
    intercept = i[:-1] - slope * left

    # If I = aV + b, then P = aV² + bV. Only a < 0 allows an interior peak.
    p = v * i
    vmp = np.where(p[:-1] >= p[1:], left, right)
    concave = slope < 0
    vertex = -intercept[concave] / (2 * slope[concave])
    vmp[concave] = np.clip(vertex, left[concave], right[concave])
    imp = i[:-1] + slope * (vmp - left)
    return pd.DataFrame({
        "v_left": left, "v_right": right, "slope_mA_per_V": slope,
        "vmp_V": vmp, "imp_mA": imp, "pmax_mW": vmp * imp,
    })


if __name__ == "__main__":
    for cell in ("A", "B"):
        peaks = interval_maxima(df.voltage_V, df[f"cell_{cell}_mA"])
        tied = np.isclose(peaks.pmax_mW, peaks.pmax_mW.max(), rtol=1e-10, atol=1e-12)
        print(f"Cell {cell} | Intervals reaching maximum power")
        print(peaks.loc[tied].round(6).to_string(index=False))
