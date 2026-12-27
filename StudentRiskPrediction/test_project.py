"""Synthetic checks for cutoff logic, joins, splits and decision thresholds."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from features import (
    ENROLLMENT_KEY,
    build_assessment_features,
    build_static_cohort,
    build_vle_features,
)
from train import (
    choose_f1_threshold,
    evaluate_probabilities,
    make_features,
    split_development_test,
)


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.cohort = pd.DataFrame({
            "code_module": ["X", "X"],
            "code_presentation": ["2014J", "2014J"],
            "id_student": [1, 2],
        })

    def test_withdrawal_on_cutoff_excluded(self):
        info = self.cohort.assign(
            final_result=["Withdrawn", "Fail"], gender="F", region="region",
            highest_education="degree", imd_band="band", age_band="group",
            num_of_prev_attempts=0, studied_credits=60, disability="N",
        )
        registration = self.cohort.assign(
            date_registration=[0, 35], date_unregistration=[35, np.nan],
        )
        tables = {
            "studentInfo": info,
            "studentRegistration": registration,
            "courses": self.cohort.iloc[:1][ENROLLMENT_KEY[:2]].assign(
                module_presentation_length=240
            ),
        }
        active = build_static_cohort(tables)
        self.assertEqual(active.id_student.tolist(), [2])
        self.assertEqual(active.at_risk.tolist(), [1])
        self.assertNotIn("final_result", active)

    def test_late_clicks_and_duplicate_days(self):
        events = pd.DataFrame({
            "code_module": "X", "code_presentation": "2014J",
            "id_student": 1, "id_site": [8, 8, 9, 10],
            "date": [0, 0, 35, 36], "sum_click": [2, 4, 1, 100],
        })
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.csv"
            events.to_csv(path, index=False)
            rows = build_vle_features(self.cohort, path, chunksize=1)
        self.assertEqual(rows.total_clicks_day35.tolist(), [7, 0])
        self.assertEqual(rows.active_days_day35.tolist(), [2, 0])
        self.assertEqual(rows.unique_resources_day35.tolist(), [2, 0])
        self.assertEqual(rows.last_activity_day_day35.tolist(), [35, -1])

    def test_assessment_requires_due_and_submitted_by_cutoff(self):
        tables = {
            "assessments": pd.DataFrame({
                "id_assessment": [10, 20, 30], "date": [30, 34, 36],
                "code_module": "X", "code_presentation": "2014J",
            }),
            "studentAssessment": pd.DataFrame({
                "id_assessment": [10, 20, 30], "id_student": 1,
                "date_submitted": [35, 36, 31], "score": [60, 100, 100],
            }),
        }
        result = build_assessment_features(tables, self.cohort)
        self.assertEqual(result.assessments_due_day35.tolist(), [2, 2])
        self.assertEqual(result.assessment_submission_rate_day35.tolist(), [0.5, 0.0])
        self.assertEqual(result.late_assessments_day35.tolist(), [1, 0])
        self.assertEqual(result.mean_assessment_score_day35.iloc[0], 60)


class ModelTests(unittest.TestCase):
    def test_split_and_model_inputs(self):
        data = pd.DataFrame({
            "id_student": np.arange(50), "code_presentation": "2014J",
            "code_module": "X", "at_risk": [0, 1] * 25,
        })
        development, test = split_development_test(data)
        self.assertTrue(development.index.intersection(test.index).empty)
        self.assertEqual(len(test), 10)
        self.assertEqual(test.at_risk.sum(), 5)
        self.assertEqual(make_features(test).columns.tolist(), ["code_module"])

    def test_threshold_ties_choose_smallest_cutoff(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.0, 0.05, 0.75, 0.8])
        threshold, _ = choose_f1_threshold(y, p)
        self.assertAlmostEqual(threshold, 0.10)
        self.assertEqual(evaluate_probabilities(y, p, threshold)["F1"], 1.0)

    def test_cutoff_includes_equal_probability(self):
        scores = evaluate_probabilities(np.array([0, 1]), np.array([0.1, 0.35]), 0.35)
        self.assertEqual(scores["Recall"], 1.0)
        self.assertEqual(scores["Precision"], 1.0)


if __name__ == "__main__":
    unittest.main()
