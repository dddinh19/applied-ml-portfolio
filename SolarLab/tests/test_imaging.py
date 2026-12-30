"""Independent numerical checks for image calibration and C11 controls."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from solarlab.imaging import _shift, _uniformity, analyze_images, run_demo


class ImagingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_equal_dark_area_different_spatial_patterns(self):
        stripe = np.full((10, 10), 1000.0)
        stripe[5, :] = 400
        dots = np.full_like(stripe, 1000.0)
        np.fill_diagonal(dots, 400)
        for image, n, largest in [(stripe, 1, 10), (dots, 10, 1)]:
            stats = _uniformity(image, 0.7)
            self.assertAlmostEqual(stats["cv"], 180 / 940)
            self.assertAlmostEqual(stats["dark_fraction"], 0.1)
            self.assertEqual(stats["dark_clusters"], n)
            self.assertEqual(stats["largest_dark_pixels"], largest)
        stripe[0, 0] = np.nan
        self.assertAlmostEqual(_uniformity(stripe, 0.7)["dark_fraction"], 10 / 99)

    def test_no_wrapped_edges(self):
        data = np.arange(12).reshape(3, 4)
        shifted = _shift(data, 1, -1)
        self.assertTrue(np.isnan(shifted[0]).all())
        self.assertTrue(np.isnan(shifted[:, -1]).all())
        np.testing.assert_array_equal(shifted[1:, :-1], data[:-1, 1:])

    def test_synthetic_regions_and_manifest_replay(self):
        demo = run_demo(self.folder)
        self.assertEqual(demo.loc[0, "active_pixels"], 4264)
        self.assertEqual(demo.loc[0, "quenching_valid_pixels"], 4261)
        self.assertEqual(demo.loc[0, "common_pixels"], 4260)
        with Image.open(self.folder / "synthetic.png") as png:
            png.verify()
        regions = pd.read_csv(self.folder / "synthetic_regions.csv")
        np.testing.assert_array_equal(regions.pixels, [3253, 377, 630])
        np.testing.assert_allclose(regions.quenching, [0.8, 0.2, 0.2])
        np.testing.assert_allclose(regions.el_relative_to_A, [1, 0.25, 0.25])
        replay = self.folder / "replay"
        result = analyze_images(self.folder / "synthetic_manifest.csv", replay)
        self.assertEqual(result.loc[0, "image_status"], "review")
        with np.load(replay / "image_0001.npz") as data, np.load(self.folder / "synthetic.npz") as original:
            for key in original:
                np.testing.assert_allclose(data[key], original[key])

    def process(self, rows):
        manifest = self.folder / "manifest.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        with patch("solarlab.imaging._plot"):
            return analyze_images(manifest, self.folder / "output")

    def test_calibration_saturation_roi_and_negative_quenching(self):
        Image.fromarray(np.uint16([[1200, 900, 4095], [200, 500, 500]])).save(self.folder / "oc.tif")
        np.save(self.folder / "dark.npy", np.full((2, 3), 200))
        np.save(self.folder / "sc.npy", [[2410, 10, 10], [240, 110, 10]])
        np.save(self.folder / "mask.npy", [[1, 1, 1], [1, 0, 0]])
        row = dict(cell_id="0002", meas_time="day1", oc="oc.tif", oc_dark="dark.npy",
                   oc_ms=1, oc_sat=4095, sc="sc.npy", sc_ms=2, sc_dark=10, sc_sat=4095,
                   mask="mask.npy", pl_matched=True, oc_floor=5)
        result = self.process([row, dict(row, cell_id="0003", pl_matched=False)])
        self.assertEqual(result.loc[0, "cell_id"], "0002")
        self.assertEqual(result.loc[0, "quenching_valid_pixels"], 2)
        self.assertAlmostEqual(result.loc[0, "quenching_median"], 0.4)
        self.assertIn("unconfirmed", result.loc[1, "image_reason"])
        self.assertTrue(pd.isna(result.loc[1, "quenching_median"]))
        with np.load(self.folder / "output/image_0001.npz") as data:
            np.testing.assert_allclose(data["quenching"], [[-0.2, 1, np.nan], [np.nan, np.nan, np.nan]])

    def test_partial_bad_batch_and_duplicate_keys(self):
        np.save(self.folder / "good.npy", np.ones((3, 4)))
        np.save(self.folder / "bad.npy", np.zeros((3, 4, 3)))
        row = dict(cell_id="ok", meas_time="day1", el="good.npy", el_ms=1, el_dark=0, el_sat=100)
        cases = [row, dict(row, cell_id="rgb", el="bad.npy"), dict(row, cell_id="zero", el_ms=0),
                 dict(row, cell_id="absent", el="unknown.tif")]
        result = self.process(cases)
        self.assertEqual(list(result.image_status), ["review", "invalid", "invalid", "invalid"])
        self.assertEqual(result.loc[0, "el_cv"], 0)
        with self.assertRaisesRegex(ValueError, "unique"):
            self.process([row, row])

    def test_valid_capture_and_fully_quenched_short_circuit(self):
        row = dict(cell_id="first", meas_time="day1", pl_matched=True, oc_floor=0)
        for key, signal in (("oc", 200), ("sc", 10), ("el", 125)):
            row[key] = key + ".npy"
            np.save(self.folder / row[key], np.full((2, 3), signal))
            row.update({key+"_ms": 1, key+"_dark": 0, key+"_sat": 255})
        report = self.process([row, dict(row, cell_id="second", sc_dark=10)])
        self.assertEqual(report.loc[0, "image_status"], "ok")
        self.assertAlmostEqual(report.loc[0, "quenching_median"], 0.95)
        self.assertEqual(report.loc[1, "image_status"], "review")
        self.assertEqual(report.loc[1, "quenching_median"], 1)
        self.assertTrue(pd.isna(report.loc[1, "pl_sc_cv"]))


if __name__ == "__main__":
    unittest.main()
