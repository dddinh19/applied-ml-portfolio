"""Endpoint slopes and a five-parameter, single-diode fit for one illuminated scan.

All resistances refer to area (Ω·cm²). The input and output current densities
are positive during generation and expressed in mA/cm². Internally use A/cm²
so the voltage across the parallel branches is U = V + J * rs in volts.
"""

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import wrightomega

# Broad numerical search bounds for single cells, not screening thresholds.
# Each triple gives the public column name and lower/upper bounds in its units.
_BOUNDS = (
    ("jph_mA_cm2", 1e-3, 500.0),
    ("j0_mA_cm2", 1e-35, 1.0),
    ("rs_ohm_cm2", 1e-5, 1e4),
    ("rsh_ohm_cm2", 1.0, 1e9),
    ("nvt_V", 0.01, 0.25),
)
_PARAMETER_NAMES, _LOWER, _UPPER = zip(*_BOUNDS)
_LOG_BOUNDS = np.log([_LOWER, _UPPER])
RESISTANCE_FIELDS = (
    "r_app_sc_ohm_cm2", "r_app_oc_ohm_cm2", *_PARAMETER_NAMES,
    "fit_rmse_mA_cm2", "fit_voc_V", "fit_r_oc_ohm_cm2",
    "fit_n_points", "fit_v_min_V", "fit_v_max_V", "fit_status",
)


def _current(voltage, params):
    """Solve J = Jph - J0 * expm1(U / a) - U / rsh for all voltages at once."""
    jph, j0, rs, rsh, a = params
    jph, j0 = jph / 1000, j0 / 1000
    if rs == 0:
        return 1000 * (jph - j0 * np.expm1(voltage / a) - voltage / rsh)

    # Eliminate U and isolate the exponential term with Lambert W.
    # wrightomega(x) = W(exp(x)) avoids forming a potentially enormous exp(x).
    d = 1 + rs / rsh
    offset = (jph + j0 - voltage / rsh) / d
    log_arg = np.log(rs * j0 / (a * d)) + (voltage + rs * (jph + j0)) / (a * d)
    return 1000 * (offset - a / rs * wrightomega(log_arg))


def predict_current(voltage_array, result_dict):
    """Predict output J (mA/cm²) for V (volts) from an analyze_resistance row."""
    v = np.asarray(voltage_array, dtype=float)
    params = np.asarray([result_dict[key] for key in _PARAMETER_NAMES], dtype=float)
    if (not np.isfinite(v).all() or not np.isfinite(params).all()
            or np.any(params[[0, 1, 3, 4]] <= 0) or params[2] < 0):
        raise ValueError("Expected finite voltages and physical single-diode parameters.")
    return _current(v, params)


def _apparent_resistance(v, j, center):
    """Estimate −dV/dJ from a local line in a ±50 mV window."""
    keep = np.abs(v - center) <= 0.05 + 1e-10
    x, y = v[keep], j[keep]
    if x.size < 3 or np.ptp(y) == 0:
        return np.nan
    x = x - x.mean()
    slope = x @ (y - y.mean()) / (x @ x)
    return -1000 / slope if slope < 0 else np.nan


def _fit(v, j, voc_v, r_sc, r_oc):
    """Fit measured J with equal weights. Use log parameters for positivity."""
    jsc = np.interp(0.0, v, j)
    rsh = np.clip(r_sc, 50, 5e4) if np.isfinite(r_sc) else 1000
    best = None
    for a in (0.03, 0.05, 0.085):
        # At open circuit the idealized differential resistance is about
        # rs + a / Jsc. At short circuit, Jph roughly offsets shunt leakage.
        rs = np.clip(r_oc - a * 1000 / jsc, 0.1, 50) if np.isfinite(r_oc) else 2.0
        jph = jsc * (1 + rs / rsh)
        j0 = max(jph - voc_v * 1000 / rsh, 0.1 * jph) / np.expm1(min(voc_v / a, 100))
        start = np.log([jph, j0, rs, rsh, a])
        candidate = least_squares(
            lambda p: _current(v, np.exp(p)) - j,
            np.clip(start, *_LOG_BOUNDS),
            bounds=_LOG_BOUNDS,
            x_scale="jac",
            max_nfev=400,
        )
        if candidate.success and (best is None or candidate.cost < best.cost):
            best = candidate
    return best


def analyze_resistance(curve, voc_v):
    """Fit one whole scan and report endpoint slopes separately from rs and rsh.

    voc_v is the measured zero-current crossing (V). fit_voc_V and
    fit_r_oc_ohm_cm2 refer to the fitted curve at its own open circuit.
    fit_status indicates whether the numerical solution is usable. Even a
    converged fit requires review of residuals before physical interpretation.
    Invalid or underdetermined inputs return a reason and missing estimates.
    """
    result = dict.fromkeys(RESISTANCE_FIELDS, np.nan)
    result["fit_status"] = "invalid_input"
    try:
        v = np.asarray(curve["voltage_V"], dtype=float)
        j = np.asarray(curve["j_out_mA_cm2"], dtype=float)
        voc_v = float(voc_v)
    except (KeyError, TypeError, ValueError):
        return result
    if (v.ndim != 1 or v.size == 0 or v.shape != j.shape or not np.isfinite(v).all()
            or not np.isfinite(j).all() or not np.isfinite(voc_v)):
        return result

    order = np.argsort(v)
    v, j = v[order], j[order]
    result.update(fit_n_points=v.size, fit_v_min_V=v[0], fit_v_max_V=v[-1])
    if np.any(np.diff(v) == 0):
        result["fit_status"] = "duplicate_voltage"
        return result
    if (v[0] > 0 or not 0 < voc_v <= v[-1] or np.min(j) > 0
            or np.interp(0.0, v, j) <= 0):
        result["fit_status"] = "insufficient_coverage"
        return result
    r_sc = _apparent_resistance(v, j, 0)
    r_oc = _apparent_resistance(v, j, voc_v)
    result.update(r_app_sc_ohm_cm2=r_sc, r_app_oc_ohm_cm2=r_oc)
    if v.size <= len(_PARAMETER_NAMES):
        result["fit_status"] = "too_few_points"
        return result

    try:
        fit = _fit(v, j, voc_v, r_sc, r_oc)
        if fit is None:
            result["fit_status"] = "no_convergence"
            return result
        params = np.exp(fit.x)
        jph, j0, rs, rsh, a = params
        # Ignoring leakage gives an upper bound on model Voc.
        model_voc = brentq(lambda u: jph - j0 * np.expm1(u / a) - 1000 * u / rsh,
                           0.0, a * np.log1p(jph / j0))
        conductance = j0 / 1000 * np.exp(model_voc / a) / a + 1 / rsh
        status = "ok"
        if np.any(np.abs(fit.x - _LOG_BOUNDS) < 1e-4):
            status = "at_parameter_bound"
        elif np.linalg.matrix_rank(fit.jac) < len(params):
            status = "rank_deficient"
        result.update(zip(_PARAMETER_NAMES, params))
        result.update(fit_rmse_mA_cm2=np.sqrt(np.mean(fit.fun**2)),
                      fit_voc_V=model_voc, fit_r_oc_ohm_cm2=rs + 1 / conductance,
                      fit_status=status)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError):
        result["fit_status"] = "numerical_failure"
    return result
