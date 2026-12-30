"""C12 regression checks for the HZB scan table and controlled data errors."""
from io import StringIO
import unittest

import numpy as np
import pandas as pd

from solarlab.measurements import (
    KEYS, build_measurement_table, load_outdoor_scans, read_batch,
)
from solarlab.validation import (
    scan_quality, validate_measurement_counts, validate_measurement_coverage,
    validate_scan_pairs,
)


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scans = load_outdoor_scans()
        cls.points = build_measurement_table(cls.scans)

    def test_expand_pairs_and_preserve_current_convention(self):
        data = self.points
        self.assertEqual(data.shape, (4935, 7))
        self.assertTrue(data.index.is_unique)
        np.testing.assert_array_equal(data.voltage_V, np.concatenate(self.scans.v))
        np.testing.assert_array_equal(data.j_raw_mA_cm2, np.concatenate(self.scans.j))
        np.testing.assert_array_equal(data.j_out_mA_cm2, -data.j_raw_mA_cm2)
        np.testing.assert_allclose(data.p_out_mW_cm2, data.voltage_V * data.j_out_mA_cm2)

    def test_pair_report_includes_the_unpaired_forward_scan(self):
        report = validate_scan_pairs(self.points)
        self.assertEqual(report.shape, (18, 5))
        self.assertEqual(report.pair_complete.sum(), 17)
        unpaired = report.loc[~report.pair_complete].iloc[0]
        self.assertEqual((unpaired.cell_id, unpaired.meas_time), ("D1_P4", "2022-01-17"))
        self.assertEqual((unpaired.FOR, unpaired.REV), (141, 0))

    def test_an_entire_direction_is_missing(self):
        for keep, missing, observed in [("FOR", "REV", 18), ("REV", "FOR", 17)]:
            with self.subTest(keep=keep):
                report = validate_scan_pairs(self.points[self.points.scan == keep])
                self.assertEqual(len(report), observed)
                self.assertTrue(report[missing].eq(0).all())
                self.assertTrue(report[keep].eq(141).all())
                self.assertFalse(report.pair_complete.any())

    def test_drop_one_point_without_losing_a_pair(self):
        data = self.points.drop(index=self.points.index[0])
        counts = validate_measurement_counts(data)
        self.assertEqual(counts.loc[~counts.count_valid, "n_points"].tolist(), [140])
        self.assertEqual(validate_scan_pairs(data).pair_complete.sum(), 17)
        self.assertEqual(validate_measurement_counts(data, 140).count_valid.sum(), 1)
        self.assertTrue(validate_measurement_counts(data, None).count_valid.isna().all())

    def test_replacing_a_point_with_a_duplicate_preserves_count(self):
        data = self.points.copy()
        data.iloc[0] = data.iloc[1]
        audit = scan_quality(data, expected_points=141)
        self.assertTrue(audit.count_valid.all())
        duplicated = audit[audit.has_duplicate_voltage]
        self.assertEqual(duplicated.n_voltages.tolist(), [140])
        self.assertEqual(duplicated.stored_order.tolist(), ["nonmonotone"])

    def test_coverage_losses_and_zero_at_an_endpoint(self):
        data = self.points
        for condition, v_ok, j_ok in [
            (data.voltage_V > 0, False, True),
            (data.j_out_mA_cm2 > 0, True, False),
            (data.voltage_V >= 0, True, True),
        ]:
            with self.subTest(v_ok=v_ok, j_ok=j_ok):
                audit = validate_measurement_coverage(data[condition])
                self.assertEqual(audit.shape, (35, 10))
                self.assertTrue(audit.v_covers_zero.eq(v_ok).all())
                self.assertTrue(audit.j_covers_zero.eq(j_ok).all())
                self.assertTrue(audit.coverage_valid.eq(v_ok and j_ok).all())

    def test_storage_order_does_not_relabel_a_reverse_scan(self):
        audit = scan_quality(self.points, expected_points=141)
        self.assertTrue(audit.coverage_valid.all())
        self.assertFalse(audit.has_duplicate_voltage.any())
        unexpected = audit[~audit.order_matches_label]
        self.assertEqual(unexpected[KEYS].values.tolist(), [["D1_P4", "2022-10-12", "REV"]])
        self.assertEqual(unexpected.stored_order.tolist(), ["ascending"])


class InputChecks(unittest.TestCase):
    def setUp(self):
        self.row = dict(cell_id="A", meas_time="2022-01-17", scan="FOR",
                        v="[0, 0.5, 1]", j="[-20, -10, 0]")

    def test_bad_records_are_isolated_and_strict_loading_raises(self):
        bad = [
            {"scan": "other"}, {"meas_time": "2022-02-30"}, {"cell_id": "  "},
            {"v": "invalid"}, {"v": "[]"}, {"j": "[0]"}, {"j": "[-10, NaN, 0]"},
            {"j": "[[1,2,3]]"}, {"v": '["bad", 1, 2]'},
        ]
        records = [self.row] + [
            {**self.row, "cell_id": f"bad-{i}", **extra} for i, extra in enumerate(bad)
        ]
        csv = pd.DataFrame(records).to_csv(index=False)
        valid, rejected = read_batch(StringIO(csv))
        self.assertEqual(valid.cell_id.tolist(), ["A"])
        self.assertEqual(rejected.record.tolist(), list(range(2, len(records) + 1)))
        self.assertTrue(rejected.reason.str.len().gt(0).all())
        with self.assertRaises(ValueError):
            load_outdoor_scans(StringIO(csv))

    def test_duplicate_identity_after_normalization_quarantines_both_rows(self):
        rows = [self.row, {**self.row, "scan": " for "}, {**self.row, "scan": "rev"}]
        valid, rejected = read_batch(StringIO(pd.DataFrame(rows).to_csv(index=False)))
        self.assertEqual(valid.scan.tolist(), ["REV"])
        self.assertEqual(rejected.record.tolist(), [1, 2])
        with self.assertRaises(ValueError):
            build_measurement_table(pd.concat([valid, valid]))

    def test_missing_required_column_and_empty_table_are_file_errors(self):
        for header in ["cell_id,meas_time,scan,v\nA,2022-01-17,FOR,[1]",
                       "cell_id,meas_time,scan,v,j\n"]:
            with self.subTest(header=header), self.assertRaises(ValueError):
                read_batch(StringIO(header))
