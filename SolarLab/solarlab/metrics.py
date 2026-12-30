"""Unique intercepts by local interpolation in acquisition order."""
import numpy as np


def value_at_zero(x, y):
    """Return y where x reaches zero, permitting a single bracket or exact point."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.ndim != 1 or x.size == 0 or x.shape != y.shape:
        raise ValueError("Expected nonempty, paired 1-D vectors")
    if not np.isfinite([x, y]).all():
        raise ValueError("A sample is not finite")
    zeros = np.flatnonzero(x == 0)
    changes = np.flatnonzero(((x[1:] < 0) & (x[:-1] > 0)) |
                             ((x[1:] > 0) & (x[:-1] < 0)))
    if len(zeros) + len(changes) == 0:
        raise ValueError("No zero crossing within sampled range")
    if len(zeros) + len(changes) > 1:
        raise ValueError("Multiple zero crossings")
    if len(zeros):
        return float(y[zeros[0]])
    left = changes[0]
    slope = (y[left + 1] - y[left]) / (x[left + 1] - x[left])
    return float(y[left] - slope * x[left])


def extract_intercepts(curve):
    v, j = curve["voltage_V"], curve["j_out_mA_cm2"]
    return {"Jsc_mA_cm2": value_at_zero(v, j), "Voc_V": value_at_zero(j, v)}
