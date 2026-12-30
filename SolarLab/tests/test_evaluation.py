"""Fixtures use invented reference labels solely to verify the calculations."""

from io import StringIO
import json
import unittest

import numpy as np
import pandas as pd

from solarlab.evaluation import evaluate_screening, rank_anomalies


def reference(rows):
    lines = [f"{cell},2022-01-17,FOR,{label}" for cell, label in rows]
    return StringIO("cell_id,meas_time,scan,needs_review\n" + "\n".join(lines))


class ExternalLabelsTests(unittest.TestCase):
    def setUp(self):
        self.scans = pd.DataFrame({
            "cell_id": ["001", "002", "003", "004", "005", "006", "007"],
            "meas_time": "2022-01-17", "scan": "FOR",
            "decision": ["REVIEW", "REVIEW", "PASS", "PASS", "FAIL", "REVIEW", "FAIL"],
        })

    def test_cost_and_key_audit(self):
        labels = reference([("005", 0), ("003", 1), ("002", 0), ("004", 0),
                            ("001", 1), ("008", 1)])
        result = evaluate_screening(self.scans, labels, 2.5, 12)
        for name, expected in {
            "n_evaluated": 4, "n_scans": 7, "n_labels": 6, "n_unlabelled": 1,
            "n_excluded_fail": 2, "n_labelled_fail": 1, "n_labels_missing_scan": 1,
            "tp": 1, "tn": 1, "fp": 1, "fn": 1, "total_cost": 14.5,
            "cost_per_evaluated_scan": 3.625, "accuracy": 0.5, "f1": 0.5,
        }.items():
            self.assertEqual(result[name], expected, name)
        json.dumps(result, allow_nan=False)

    def test_undefined_rates_are_null(self):
        result = evaluate_screening(self.scans, reference([("004", 0)]))
        self.assertEqual(result["specificity"], 1.0)
        self.assertEqual(result["total_cost"], 0.0)
        for rate in ["precision", "recall", "f1"]:
            self.assertIsNone(result[rate])
        for rows in [[], [("005", 0)], [("999", 1)]]:
            result = evaluate_screening(self.scans, reference(rows))
            self.assertEqual(result["n_evaluated"], 0)
            self.assertIsNone(result["accuracy"])
            self.assertIsNone(result["total_cost"])
            json.dumps(result, allow_nan=False)

    def test_reject_bad_labels_or_costs(self):
        for rows in [[("001", 1), ("001", 1)], [("001", "yes")], [("", 1)]]:
            with self.assertRaises(ValueError):
                evaluate_screening(self.scans, reference(rows))
        for cost in [-1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                evaluate_screening(self.scans, reference([]), cost)
        with self.assertRaises(ValueError):
            evaluate_screening(pd.concat([self.scans] * 2), reference([]))


class NeighbourTests(unittest.TestCase):
    def test_isolation_within_direction_only(self):
        scans = pd.DataFrame({
            "scan": ["FOR"] * 6 + ["REV"] * 3,
            "decision": ["PASS"] * 5 + ["FAIL", "PASS", "PASS", "REVIEW"],
            "Voc_V": [1, 1, 1, 1, 0.5, 10, 1, 1, 1],
            "Jsc_mA_cm2": 20, "Vmp_V": 0.8, "FF": 0.7,
        }, index=[2, 2, 5, 4, 3, 10, 7, 8, 9])
        result = rank_anomalies(scans)
        self.assertEqual(result.name, "anomaly_score")
        self.assertTrue(result.index.equals(scans.index))
        np.testing.assert_allclose(result.iloc[:5], [0, 0, 0, 0, 1])
        self.assertTrue(result.iloc[5:].isna().all())

    def test_ignore_incomplete_vectors_and_preserve_scale(self):
        scans = pd.DataFrame({
            "scan": "FOR", "Voc_V": [1., 2., 3., 4., np.nan], "Jsc_mA_cm2": 20,
            "Vmp_V": 0.8, "FF": 0.7, "cell_id": list("ABCDE"),
        })
        result = rank_anomalies(scans)
        self.assertTrue(np.isnan(result.iloc[-1]))
        self.assertAlmostEqual(result.iloc[0], 2 / 1.5)
        pd.testing.assert_series_equal(
            result, rank_anomalies(scans.assign(Voc_V=scans.Voc_V * 1000, cell_id="X")))
        self.assertTrue(rank_anomalies(scans.drop(columns="FF")).isna().all())
