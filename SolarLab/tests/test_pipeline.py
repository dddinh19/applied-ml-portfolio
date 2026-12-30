"""End-to-end checks using a private output folder for each invocation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from solarlab.measurements import OUTDOOR_CSV, KEYS
from solarlab.pipeline import run_pipeline
from solarlab.screening import Rules


class TestPipeline(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.source = self.base / "input.csv"
        self.out = self.base / "run"
        self.scans = pd.read_csv(OUTDOOR_CSV)

    def execute(self, data, **options):
        data.to_csv(self.source, index=False)
        run_pipeline(self.source, self.out, **options)
        return pd.read_csv(self.out / "scans.csv")

    def test_bundled_data_and_optical_demo_are_separate(self):
        result = run_pipeline(output_dir=self.out, demo=True)
        self.assertEqual(result, json.loads((self.out / "summary.json").read_text()))
        self.assertEqual((result["n_points"], result["n_scans"], result["n_fits"]), (4935, 35, 35))
        self.assertEqual((result["n_compared_pairs"], result["n_pairs"]), (17, 18))
        self.assertEqual(result["decisions"], dict(PASS=14, REVIEW=21, FAIL=0))
        t = pd.read_csv(self.out / "scans.csv")
        self.assertFalse(t.duplicated(KEYS).any())
        self.assertTrue(t.image_status.eq("unavailable").all())
        np.testing.assert_allclose(t.PCE_pct, t.Pmax_mW_cm2)
        np.testing.assert_allclose(t.Vmp_over_Voc * t.Jmp_over_Jsc, t.FF)
        self.assertAlmostEqual(t.pmax_change_pct.min(), -27.045185, places=5)
        self.assertEqual(t.loc[~t.order_matches_label, "scan"].tolist(), ["REV"])
        single = t[~t.pair_complete].iloc[0]
        self.assertTrue(np.isnan(single.HI_vs_FOR_percent))
        self.assertGreater(single.Pmax_mW_cm2, 0)
        html = (self.out / "SolarLab.html").read_text()
        payload = json.loads(html.split('id="data" type="application/json">')[1].split("</script>")[0])
        self.assertEqual(len(payload["rows"]), 35)
        self.assertEqual(len(payload["pairs"]), 18)
        self.assertTrue(payload["demo"].startswith("data:image/png"))
        self.assertFalse(payload["maps"])
        self.assertNotIn("{{payload}}", html)
        self.assertNotIn("<script src=", html)

    def test_protocol_is_never_assumed_for_new_file(self):
        source = self.scans.iloc[:2]
        t = self.execute(source)
        self.assertTrue(t.PCE_pct.isna().all())
        self.assertTrue(t.count_valid.isna().all())
        self.assertTrue(t.decision.eq("PASS").all())
        u = self.execute(source, irradiance=80, expected_points=142, rules=Rules(min_ff=.9))
        np.testing.assert_allclose(u.PCE_pct, u.Pmax_mW_cm2 / .8)
        self.assertTrue(u.reasons.str.contains("unexpected point count").all())
        self.assertTrue(u.reasons.str.contains("low FF").all())

    def test_malformed_record_and_missing_coverage_do_not_abort_the_batch(self):
        source = self.scans.iloc[:3].copy()
        source.loc[1, "j"] = "[1,2]"
        source.loc[2, "v"] = "[0.1,0.2,0.3]"
        source.loc[2, "j"] = "[-20,-16,5]"
        result = self.execute(source)
        self.assertEqual(result.decision.tolist(), ["REVIEW", "FAIL"])
        self.assertTrue(pd.isna(result.iloc[1].FF))
        rejected = pd.read_csv(self.out / "rejected.csv")
        self.assertEqual(rejected.record.tolist(), [2])
        self.assertIn("lengths", rejected.reason.iloc[0])

    def test_both_directions_invalid_are_retained_but_not_compared(self):
        source = self.scans.iloc[:2].assign(v="[-1,0,1,2]", j="[-1,-2,1,-1]")
        t = self.execute(source)
        self.assertTrue(t.decision.eq("FAIL").all())
        self.assertTrue(t.HI_vs_FOR_percent.isna().all())
        self.assertTrue(t.pair_complete.all())
        self.assertEqual(t.fit_status.tolist(), ["skipped", "skipped"])

    def test_different_start_dates_and_unsorted_input(self):
        t = self.execute(self.scans.iloc[[10, 9, 7, 4, 2]])
        first_reverse = t.query("cell_id == 'D1_P4' and scan == 'REV'").iloc[0]
        self.assertEqual(first_reverse.baseline_meas_time, "2022-04-13")
        self.assertEqual(first_reverse.pmax_change_pct, 0)
        later = t.query("cell_id == 'D1_P2' and meas_time == '2022-04-13'").iloc[0]
        self.assertEqual(later.baseline_meas_time, "2022-01-17")

    def test_labels_and_optical_set_are_joined_only_by_keys(self):
        frame = np.arange(1, 26, dtype=np.uint16).reshape(5, 5)
        np.save(self.base / "el.npy", frame)
        manifest = self.base / "images.csv"
        pd.DataFrame([dict(cell_id=cell, meas_time="2022-01-17", el="el.npy", el_ms=1,
                           el_dark=0, el_sat=4095) for cell in ["D1_P1", "other"]]).to_csv(manifest, index=False)
        labels = self.base / "labels.csv"
        self.scans.loc[:2, KEYS].assign(needs_review=[1, 0, 1]).to_csv(labels, index=False)
        t = self.execute(self.scans.head(3), labels=labels, image_manifest=manifest,
                         false_negative_cost=9, false_positive_cost=2)
        self.assertEqual(t.image_status.tolist(), ["review", "review", "unavailable"])
        summary = json.loads((self.out / "summary.json").read_text())
        self.assertEqual(summary["n_matched_images"], 1)
        self.assertEqual(summary["evaluation"]["n_evaluated"], 3)
        self.assertEqual(summary["evaluation"]["total_cost"], 2)

    def test_regression_untrusted_cell_id_cannot_close_script_element(self):
        evil = "</script><div>example</div>"
        self.execute(self.scans.head(1).assign(cell_id=evil))
        self.assertNotIn(evil, (self.out / "SolarLab.html").read_text())

    def test_bad_configuration_and_colliding_output(self):
        with self.assertRaises(ValueError):
            run_pipeline(OUTDOOR_CSV, self.out, irradiance=0)
        with self.assertRaises(ValueError):
            Rules(min_ff=70)
        data = self.base / "measurements.csv"
        self.scans.head(1).to_csv(data, index=False)
        before = data.read_bytes()
        with self.assertRaises(ValueError):
            run_pipeline(data, self.base)
        self.assertEqual(data.read_bytes(), before)
