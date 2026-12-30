"""C12 single-scan, batch and maximum-power tests, independent of the CLI."""
import unittest

import numpy as np
import pandas as pd

from solarlab.measurements import (
    KEYS, build_measurement_table, load_outdoor_scans, select_curve,
)
from solarlab.performance import (
    METRICS, build_performance_table, extract_performance_metrics, interpolated_mpp,
)


class PerformanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = load_outdoor_scans()
        cls.points = build_measurement_table(cls.scans)
        cls.curve = select_curve(cls.scans, "D1_P2", "2022-01-17", "FOR")

    def test_all_35_rows_match_their_individual_curves(self):
        table = build_performance_table(self.points)
        self.assertEqual(table.shape, (35, 9))
        self.assertFalse(table.duplicated(KEYS).any())
        self.assertNotIn("PCE_pct", table)
        self.assertTrue(table.FF.between(0, 1).all())
        by_key = table.set_index(KEYS)
        for key in self.scans[KEYS].itertuples(index=False, name=None):
            with self.subTest(key=key):
                single = extract_performance_metrics(select_curve(self.scans, *key))
                np.testing.assert_allclose(by_key.loc[key, METRICS],
                                           [single[name] for name in METRICS])

    def test_known_forward_and_reverse_results(self):
        for scan, expected in [
            ("FOR", [20.5775, 1.148584093, 0.97, 18.16375, 17.6188375, 0.745455704]),
            ("REV", [20.61563, 1.146125454, 0.96, 18.49, 17.7504, 0.751241161]),
        ]:
            curve = select_curve(self.scans, "D1_P2", "2022-01-17", scan)
            out = extract_performance_metrics(curve)
            fields = ["Jsc_mA_cm2", "Voc_V", "Vmp_V", "Jmp_mA_cm2", "Pmax_mW_cm2", "FF"]
            np.testing.assert_allclose([out[name] for name in fields], expected, atol=1e-8)

    def test_mpp_uses_positions_safely_for_unusual_index_labels(self):
        expected = extract_performance_metrics(self.curve)
        for labels in [np.arange(len(self.curve)) * 7 + 282, [1] * len(self.curve)]:
            curve = self.curve.set_axis(labels)
            self.assertEqual(extract_performance_metrics(curve), expected)

    def test_pce_needs_explicit_positive_irradiance(self):
        table = build_performance_table(self.points, irradiance=80)
        np.testing.assert_allclose(table.PCE_pct, 100 * table.Pmax_mW_cm2 / 80)
        self.assertAlmostEqual(extract_performance_metrics(self.curve, 100)["PCE_pct"],
                               17.6188375)
        for pin in (0, -5, np.nan, np.inf):
            with self.subTest(pin=pin), self.assertRaises(ValueError):
                extract_performance_metrics(self.curve, pin)

    def test_interpolation_uses_a_quadratic_peak_within_each_linear_segment(self):
        # J = 20(1 - V) has its true peak at 0.5 V, between measurements.
        sample = pd.DataFrame({"voltage_V": [0, 0.4, 0.8, 1], "j_out_mA_cm2": [20, 12, 4, 0]},
                              index=[8, 10, 13, 21])
        for curve in [sample, sample.iloc[::-1]]:
            measured = extract_performance_metrics(curve)
            interp = interpolated_mpp(curve)
            self.assertAlmostEqual(measured["Pmax_mW_cm2"], 4.8)
            self.assertAlmostEqual(interp["Vmp_interp_V"], 0.5)
            self.assertAlmostEqual(interp["Jmp_interp_mA_cm2"], 10)
            self.assertAlmostEqual(interp["Pmax_interp_mW_cm2"], 5.0)
        self.assertAlmostEqual(interpolated_mpp(self.curve)["Pmax_interp_mW_cm2"],
                               17.619115977)

    def test_invalid_or_ambiguous_data_cannot_produce_a_measured_ff(self):
        for v, j in [
            ([0, 0.5, 1], [-20, -10, 0]),        # raw sign
            ([0, 0.5, 1], [20, np.nan, 0]),      # missing current
            ([0, 0.5, 1], [20, 10, 1]),          # no open circuit
            ([0, 0.5, 1], [20, 50, 0]),          # FF > 1
            ([0, 0.5, 0.5, 1], [20, 11, 10, 0]), # repeated voltage
            ([0, 0.4, 0.8, 1], [20, 2, -1, 1]), # multiple zero crossings
        ]:
            data = pd.DataFrame({"voltage_V": v, "j_out_mA_cm2": j})
            with self.subTest(v=v, j=j), self.assertRaises(ValueError):
                extract_performance_metrics(data)

    def test_reject_inconsistent_stored_power(self):
        with self.assertRaises(ValueError):
            extract_performance_metrics(self.curve.assign(p_out_mW_cm2=0.0))
