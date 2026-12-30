"""C2 · Combine resistors and locate the intersection of a load line and I–V data."""

import numpy as np

if __package__:
    from .electricity import paired_iv
else:
    from electricity import paired_iv


def _resistors(values):
    r = np.asarray(values, dtype=float)
    if r.ndim != 1 or not r.size or not np.isfinite(r).all() or (r <= 0).any():
        raise ValueError("Use a nonempty vector of finite, positive resistances in Ω.")
    return r


def series_resistance(resistances):
    """Series resistances add directly, in ohms."""
    return float(_resistors(resistances).sum())


def parallel_resistance(resistances):
    """Parallel conductances (1/R) add. Return the equivalent resistance in ohms."""
    r = _resistors(resistances)
    return float(1.0 / np.sum(1.0 / r))


def operating_point(v, i_ma, resistance_ohm):
    """Intersect cell and load currents. Return voltage (V), current (mA), power (mW)."""
    v, i_ma = paired_iv(v, i_ma)
    if np.ndim(resistance_ohm) != 0 or not np.isfinite(resistance_ohm) or resistance_ohm <= 0:
        raise ValueError("Load resistance must be a finite positive scalar in Ω.")
    # The teaching curves have a single crossing as the load current rises.
    gap = 1000 * v / resistance_ohm - i_ma
    if not (np.all(np.diff(gap) > 0) and gap[0] <= 0 <= gap[-1]):
        raise ValueError("Expected an increasing load-current gap spanning zero.")
    voltage = float(np.interp(0.0, gap, v))
    current = 1000 * voltage / resistance_ohm
    return voltage, current, voltage * current


if __name__ == "__main__":
    if __package__:
        from .electricity import df
    else:
        from electricity import df

    pair = [20, 20]
    loads = {"Series": series_resistance(pair), "Single": pair[0],
             "Parallel": parallel_resistance(pair)}
    for label, load in loads.items():
        v, i, p = operating_point(df.voltage_V, df.cell_B_mA, load)
        print(f"Cell B | {label:8} | {load:g} Ω | {v:.3f} V | {i:.2f} mA | {p:.2f} mW")
