"""C3 · Energy partition for individual photons in an ideal single-gap absorber."""

import numpy as np
import pandas as pd


def analyze_photons(wavelengths_nm, band_gap_ev):
    """A photon with E ≥ Eg produces one pair. Ignore reflection and collection losses."""
    wavelength = np.asarray(wavelengths_nm, dtype=float)
    if wavelength.ndim != 1 or not wavelength.size:
        raise ValueError("Supply a nonempty vector of wavelengths in nm.")
    if not np.isfinite(wavelength).all() or (wavelength <= 0).any():
        raise ValueError("Every wavelength must be finite and positive.")
    if np.ndim(band_gap_ev) != 0 or not np.isfinite(band_gap_ev) or band_gap_ev <= 0:
        raise ValueError("The band gap must be a finite positive scalar in eV.")

    energy = 1240.0 / wavelength  # hc ≈ 1240 eV·nm
    excited = energy >= band_gap_ev
    return pd.DataFrame({
        "Wavelength (nm)": wavelength,
        "Energy (eV)": energy,
        "Can excite": excited,
        "Thermalization (eV)": np.maximum(energy - band_gap_ev, 0.0),
        "Transmission (eV)": np.where(excited, 0.0, energy),
    })


if __name__ == "__main__":
    sample = analyze_photons([400, 500, 600, 700, 775, 850, 1000], 1.6)
    print(sample.to_string(index=False, float_format="{:.3f}".format))
