"""Independent checks of the current solver, resistance estimates and fit flags."""

import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from solarlab.resistance import RESISTANCE_FIELDS, analyze_resistance, predict_current


def synthetic_curve():
    """Generate noiseless data by solving for U implicitly, independently of the fit."""
    params = dict(jph_mA_cm2=20.0, j0_mA_cm2=1e-9, nvt_V=0.045,
                  rs_ohm_cm2=2.7, rsh_ohm_cm2=720.0)
    def current(u):
        return 0.020 - 1e-12 * np.expm1(u / 0.045) - u / 720.0

    voc = brentq(current, 0.0, 1.2)
    v = np.linspace(-0.2, 1.2, 141)
    u = [brentq(lambda z: z - 2.7 * current(z) - x, -0.5, 1.5, xtol=1e-14)
         for x in v]
    j = 1000 * current(np.asarray(u))
    return params, voc, pd.DataFrame({"voltage_V": v, "j_out_mA_cm2": j})


class ResistanceTests(unittest.TestCase):
    def test_solver_recovery_and_reversed_input(self):
        params, voc, curve = synthetic_curve()
        predicted = predict_current(curve["voltage_V"], params)
        np.testing.assert_allclose(predicted, curve["j_out_mA_cm2"], atol=1e-10)
        for data in (curve, curve.iloc[::-1]):
            result = analyze_resistance(data, voc)
            self.assertEqual(result["fit_status"], "ok")
            for name, value in params.items():
                self.assertAlmostEqual(result[name] / value, 1.0, places=5)
            self.assertLess(result["fit_rmse_mA_cm2"], 1e-7)
            self.assertAlmostEqual(result["fit_voc_V"], voc, places=8)
            # The open-circuit differential includes diode and shunt contributions.
            self.assertGreater(result["fit_r_oc_ohm_cm2"], result["rs_ohm_cm2"])

    def test_zero_series_resistance_limit(self):
        params, _, curve = synthetic_curve()
        params["rs_ohm_cm2"] = 0
        v = curve["voltage_V"].to_numpy()
        expected = 20 - 1e-9 * np.expm1(v / 0.045) - 1000 * v / 720
        np.testing.assert_allclose(predict_current(v, params), expected, atol=1e-10)
        params["rs_ohm_cm2"] = -1
        with self.assertRaises(ValueError):
            predict_current(v, params)

    def test_c9_reference_scans_and_current_balance(self):
        path = Path(__file__).resolve().parents[1] / "data" / "outdoor_jvs.csv"
        scans = pd.read_csv(path, converters={"v": json.loads, "j": json.loads})
        target = scans[(scans.cell_id == "D1_P2") & (scans.meas_time == "2022-01-17")]
        for scan, voc, sc, oc, rs, rsh, rmse in (
            ("FOR", 1.148584093, 1520, 5.05, 2.24, 895, 0.080),
            ("REV", 1.146125454, 1724, 4.91, 2.16, 1072, 0.086),
        ):
            row = target[target.scan == scan].iloc[0]
            v = np.asarray(row.v)
            j = -np.asarray(row.j)
            result = analyze_resistance({"voltage_V": v, "j_out_mA_cm2": j}, voc)
            self.assertEqual(result["fit_status"], "ok")
            self.assertEqual(result["fit_n_points"], 141)
            self.assertAlmostEqual(result["r_app_sc_ohm_cm2"], sc, delta=1)
            self.assertAlmostEqual(result["r_app_oc_ohm_cm2"], oc, delta=0.01)
            self.assertAlmostEqual(result["rs_ohm_cm2"], rs, delta=0.01)
            self.assertAlmostEqual(result["rsh_ohm_cm2"], rsh, delta=1)
            self.assertAlmostEqual(result["fit_rmse_mA_cm2"], rmse, delta=0.001)
            predicted = predict_current(v, result)
            u = v + result["rs_ohm_cm2"] * predicted / 1000
            diode = result["j0_mA_cm2"] * np.expm1(u / result["nvt_V"])
            leakage = 1000 * u / result["rsh_ohm_cm2"]
            np.testing.assert_allclose(predicted, result["jph_mA_cm2"] - diode - leakage,
                                       atol=1e-9)
            self.assertAlmostEqual(np.sqrt(np.mean((predicted - j) ** 2)),
                                   result["fit_rmse_mA_cm2"], places=10)

    def test_inadequate_data_never_return_fitted_resistances(self):
        _, voc, curve = synthetic_curve()
        for data, expected in [
            (curve.iloc[0:0], "invalid_input"),
            (curve.assign(voltage_V=np.nan), "invalid_input"),
            (curve.iloc[:50], "insufficient_coverage"),
            (curve.iloc[[0, 1, 2, 2]], "duplicate_voltage"),
            (curve.iloc[[0, 20, 90, 120, 140]], "too_few_points"),
        ]:
            result = analyze_resistance(data, voc)
            self.assertEqual(set(result), set(RESISTANCE_FIELDS))
            self.assertEqual(result["fit_status"], expected)
            self.assertTrue(np.isnan(result["rs_ohm_cm2"]))
            self.assertTrue(np.isnan(result["rsh_ohm_cm2"]))

    def test_nonnegative_sc_slope_has_no_positive_resistance(self):
        for j in ([19, 20, 21, 0], [20, 20, 20, 0]):
            curve = {"voltage_V": [-0.01, 0, 0.01, 1], "j_out_mA_cm2": j}
            result = analyze_resistance(curve, 1)
            self.assertTrue(np.isnan(result["r_app_sc_ohm_cm2"]))
