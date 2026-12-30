"""Positive-output photovoltaic metrics. Keep measured and interpolated MPP separate."""
import numpy as np
import pandas as pd

from .electricity import interval_maxima
from .measurements import KEYS
from .metrics import extract_intercepts
from .validation import storage_order

METRICS = ["Jsc_mA_cm2", "Voc_V", "Vmp_V", "Jmp_mA_cm2", "Pmax_mW_cm2", "FF"]


def extract_performance_metrics(curve, irradiance=None):
    """Measured maximum within the power-producing quadrant. FF is a fraction."""
    v, j = curve.voltage_V.to_numpy(float), curve.j_out_mA_cm2.to_numpy(float)
    if not np.isfinite([v, j]).all() or storage_order(v) == "nonmonotone":
        raise ValueError("Need finite samples and strictly monotone voltage")
    out = extract_intercepts(curve)
    voc, jsc = out["Voc_V"], out["Jsc_mA_cm2"]
    if min(voc, jsc) <= 0:
        raise ValueError("Nonpositive Voc or Jsc. Verify current sign and illumination")
    p = v * j
    if "p_out_mW_cm2" in curve and not np.allclose(p, curve.p_out_mW_cm2):
        raise ValueError("Stored output power differs from V × J")
    # Positions stay valid even if groupby preserves nonconsecutive or repeated labels.
    k = np.argmax(np.where((v >= 0) & (j >= 0), p, -np.inf))
    if not 0 < p[k] <= voc * jsc:
        raise ValueError("No usable measured peak or FF outside (0, 1]")
    out.update(Vmp_V=float(v[k]), Jmp_mA_cm2=float(j[k]), Pmax_mW_cm2=float(p[k]),
               FF=float(p[k] / (voc * jsc)))
    if irradiance is not None:
        if not np.isfinite(irradiance) or irradiance <= 0:
            raise ValueError("Irradiance must be positive, in mW/cm²")
        out["PCE_pct"] = float(100 * p[k] / irradiance)
    return out


def interpolated_mpp(curve):
    """Find the vertex of V*(a*V+b) on each sampled line segment, no extrapolation."""
    ordered = curve.sort_values("voltage_V")
    peaks = interval_maxima(ordered.voltage_V, ordered.j_out_mA_cm2)
    candidates = peaks[(peaks.vmp_V >= 0) & (peaks.imp_mA >= 0)]
    winner = candidates.loc[candidates.pmax_mW.idxmax()]
    return {"Vmp_interp_V": winner.vmp_V, "Jmp_interp_mA_cm2": winner.imp_mA,
            "Pmax_interp_mW_cm2": winner.pmax_mW}


def build_performance_table(measurements, irradiance=None):
    """Strict notebook helper. The CLI also records failed scans and their reasons."""
    records = []
    for key, curve in measurements.groupby(KEYS, sort=False):
        records.append({**dict(zip(KEYS, key)), **extract_performance_metrics(curve, irradiance)})
    columns = [*KEYS, *METRICS] + (["PCE_pct"] if irradiance is not None else [])
    return pd.DataFrame(records, columns=columns)
