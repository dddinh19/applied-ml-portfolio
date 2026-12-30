"""C5 · An ideal solar cell combines a photocurrent source and a parallel diode."""

import numpy as np
import pandas as pd

if __package__:
    from .diode import analyze_diode
else:
    from diode import analyze_diode

Q = 1.6e-19  # Elementary charge in coulombs, rounded as in the C5 exercise.


def calculate_photocurrent(photon_flux, eqe, area_cm2):
    """Return amperes from the collected photon rate in matching wavelength bins.

    Flux is already integrated per bin in photons/(cm² s). EQE is the external
    quantum efficiency as a fraction, assuming at most one pair per photon.
    """
    flux = np.asarray(photon_flux, dtype=float)
    efficiency = np.asarray(eqe, dtype=float)
    if flux.ndim != 1 or not flux.size or efficiency.shape != flux.shape:
        raise ValueError("Flux and EQE must be nonempty vectors of equal length.")
    if not np.isfinite(flux).all() or (flux < 0).any():
        raise ValueError("Photon flux must be finite and nonnegative.")
    if not np.all((efficiency >= 0) & (efficiency <= 1)):
        raise ValueError("Use EQE fractions between zero and one.")
    if np.ndim(area_cm2) != 0 or not np.isfinite(area_cm2) or area_cm2 <= 0:
        raise ValueError("Cell area must be a finite positive scalar in cm².")
    return float(Q * area_cm2 * (flux @ efficiency))


def analyze_solar_cell(voltage, I0, VT, Iph):
    """Calculate output I and P from a constant Iph (A) over the voltage sweep (V).

    Positive output current flows through the external load from A to B.
    At a forward voltage above open circuit the cell absorbs power.
    """
    if np.ndim(Iph) != 0 or not np.isfinite(Iph) or Iph < 0:
        raise ValueError("Photocurrent must be a finite nonnegative scalar in A.")
    diode = analyze_diode(voltage, I0, VT)
    v = diode["Voltage (V)"]
    dark = diode["Diode current (A)"]
    output = Iph - dark
    return pd.DataFrame({
        "Voltage (V)": v,
        "Photocurrent (A)": float(Iph),
        "Diode current (A)": dark,
        "Output current (A)": output,
        "Power (W)": v * output,
    })


if __name__ == "__main__":
    iph = calculate_photocurrent([5e10, 3e10, 2e10], [0.8, 0.75, 0.0], 1.0)
    i0, vt = 1e-9, 0.026
    sweep = analyze_solar_cell([0, 0.018, 0.036, 0.054], i0, vt, iph)
    print(sweep.to_string(index=False, float_format="{:.6g}".format))
    print(f"Open-circuit voltage (V): {vt * np.log1p(iph / i0):.8f}")
