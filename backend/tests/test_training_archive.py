from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.domain.project import demo_rows  # noqa: E402
from src.domain.training_archive import (  # noqa: E402
    ArchivedReadError,
    WheelTrainingLedger,
    full_retrain,
)


class ArchivedWheelTrainingTests(unittest.TestCase):
    def setUp(self):
        self.rows = demo_rows()
        self.train_wheel = sorted({row["wheel_id"] for row in self.rows
                                   if row["split"] == "train"})[0]
        self.replacement = [
            dict(row, reference_mm=row["reference_mm"] + 0.05)
            for row in self.rows if row["wheel_id"] == self.train_wheel
        ]

    def test_archive_closes_raw_read_surface(self):
        ledger = WheelTrainingLedger(self.rows)
        receipt = ledger.archive_training_points()
        expected_points = sum(row["split"] == "train" for row in self.rows)
        self.assertEqual(receipt["points"], expected_points)
        self.assertTrue(receipt["archive_readable_by_training"] is False)
        with self.assertRaises(ArchivedReadError):
            ledger.read_raw_points()
        with self.assertRaises(ArchivedReadError):
            ledger.read_archive()

    def test_whole_wheel_correction_matches_full_retrain(self):
        ledger = WheelTrainingLedger(self.rows)
        ledger.archive_training_points()
        ledger.correct_wheel(self.train_wheel, self.replacement, idempotency_key="correct-1")
        published = ledger.retrain()
        expected = full_retrain([
            *[row for row in self.rows if row["wheel_id"] != self.train_wheel],
            *self.replacement,
        ])
        self.assertEqual(
            published["coefficients"]["fourier"]["coefficients"],
            expected["coefficients"]["fourier"]["coefficients"])
        self.assertEqual(published["holdout_errors"], expected["holdout_errors"])

    def test_withdrawal_matches_full_retrain(self):
        ledger = WheelTrainingLedger(self.rows)
        ledger.archive_training_points()
        wheel = sorted({row["wheel_id"] for row in self.rows if row["split"] == "holdout"})[0]
        ledger.withdraw_wheel(wheel, idempotency_key="withdraw-1")
        published = ledger.retrain()
        expected = full_retrain([row for row in self.rows if row["wheel_id"] != wheel])
        self.assertEqual(published["holdout_errors"], expected["holdout_errors"])

    def test_concurrent_corrections_both_apply_and_retry_is_idempotent(self):
        ledger = WheelTrainingLedger(self.rows)
        wheels = sorted({row["wheel_id"] for row in self.rows if row["split"] == "train"})[:2]
        barrier = threading.Barrier(2)

        def correct(index, wheel_id):
            rows = [dict(row, reference_mm=row["reference_mm"] + 0.01 * (index + 1))
                    for row in self.rows if row["wheel_id"] == wheel_id]
            barrier.wait()
            return ledger.correct_wheel(wheel_id, rows, idempotency_key=f"key-{index}")

        threads = [threading.Thread(target=correct, args=(index, wheel_id))
                   for index, wheel_id in enumerate(wheels)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(ledger.data_version, 3)
        self.assertEqual(sum(event["type"] == "wheel.correct" for event in ledger.events), 2)

        repeated = self.replacement
        first = ledger.correct_wheel(self.train_wheel, repeated, idempotency_key="same")
        second = ledger.correct_wheel(self.train_wheel, repeated, idempotency_key="same")
        self.assertEqual(first["data_version"], second["data_version"])
        self.assertTrue(second["idempotent_replay"])

    def test_stale_training_cannot_overwrite_new_release(self):
        ledger = WheelTrainingLedger(self.rows)
        first_ticket = ledger.prepare_training(job_id="old")
        ledger.correct_wheel(self.train_wheel, self.replacement, idempotency_key="change")
        second_ticket = ledger.prepare_training(job_id="new")

        stale = ledger.complete_training(first_ticket, {"coefficients": {"old": True},
                                                        "holdout_errors": {"all": []}})
        self.assertEqual(stale["status"], "stale")
        self.assertIsNone(ledger.read_model())

        bundle = full_retrain(ledger.active_rows())
        published = ledger.complete_training(second_ticket, bundle)
        self.assertTrue(published["complete"])
        self.assertEqual(ledger.read_model()["version"], published["version"])

    def test_partial_holdout_errors_keep_last_complete_release(self):
        ledger = WheelTrainingLedger(self.rows)
        first = ledger.retrain(job_id="first")
        self.assertEqual(ledger.read_model()["version"], first["version"])

        ticket = ledger.prepare_training(job_id="partial")
        partial = ledger.complete_training(ticket, coefficients={"fourier": {"ready": True}})
        self.assertEqual(partial["status"], "partial")
        readback = ledger.read_model()
        self.assertEqual(readback["version"], first["version"])
        self.assertNotIn("ready", readback["coefficients"].get("fourier", {}))

        completed = ledger.complete_training(
            ticket, holdout_errors={"all": {"fourier_mae_mm": 0.1}})
        self.assertTrue(completed["complete"])
        self.assertEqual(ledger.read_model()["holdout_errors"]["all"]["fourier_mae_mm"], 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
