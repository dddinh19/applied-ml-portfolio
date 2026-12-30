"""C4 · Ideal diode in the dark, with V = V_A − V_B and A on the p side."""

import numpy as np
import pandas as pd


def analyze_diode(voltage, I0, VT):
    """Return current components in A. Positive diode current flows from A to B.

    I0 is the reverse saturation current magnitude (A), VT the thermal voltage
    (V). The ideality factor is one in this teaching model.
    """
    v = np.atleast_1d(np.asarray(voltage, dtype=float))
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("Supply one finite voltage or a nonempty 1D voltage array.")
    for name, value in (("I0", I0), ("VT", VT)):
        if np.ndim(value) != 0 or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive scalar.")

    with np.errstate(over="raise"):
        try:
            x = v / VT
            forward = I0 * np.exp(x)
            # Near equilibrium exp(x) may round to 1. expm1 preserves the difference.
            net = I0 * np.expm1(x)
        except FloatingPointError as error:
            raise ValueError("Diode sweep exceeds the numerical range.") from error
    return pd.DataFrame({
        "Voltage (V)": v,
        "Diffusion current (A)": forward,
        "Drift current (A)": -float(I0),
        "Diode current (A)": net,
    })


if __name__ == "__main__":
    sweep = analyze_diode([-0.018, 0, 0.018, 0.036, 0.054], 1e-9, 0.026)
    print(sweep.to_string(index=False, float_format="{:.6g}".format))
