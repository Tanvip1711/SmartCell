"""Checks the evaluation script's metric maths against scikit-learn, using a fake predictor.

These tests validate the evaluation CODE (counts, metrics, files written, failed-case handling).
They say nothing about model quality - run tests/evaluate_pipeline.py with the real models for that.
"""
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_pipeline as ev  # noqa: E402


class FakeClient:
    """Returns scripted predictions keyed by filename through the same JSON shape as /api/predict."""
    def __init__(self, script):
        self.script = script

    def post(self, url, data=None, content_type=None):
        name = data["bloodImage"][1]
        pred = self.script[name]

        class R:
            status_code = 200 if pred != "HTTP500" else 500

            @staticmethod
            def get_json():
                if pred == "HTTP500":
                    return {"error": "boom"}
                return {"prediction": pred, "confidence": 88.0, "ai_error": None if pred else "AI unavailable",
                        "processing_time": {"opencv_seconds": 0.1, "ai_seconds": 0.4, "total_seconds": 0.5}}
        return R()


class EvaluationTests(unittest.TestCase):
    def test_metrics_match_sklearn_and_failures_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "0_normal").mkdir(); (tmp / "1_blast").mkdir()
            script = {}
            plan = [("0_normal", "normal"), ("0_normal", "normal"), ("0_normal", "normal"), ("0_normal", "lymphoblast"),
                    ("1_blast", "lymphoblast"), ("1_blast", "lymphoblast"), ("1_blast", "normal"),
                    ("1_blast", None), ("0_normal", "HTTP500")]
            for i, (folder, pred) in enumerate(plan):
                name = f"img{i}.png"
                cv2.imwrite(str(tmp / folder / name), np.full((20, 20, 3), 50, np.uint8))
                script[name] = pred
            items = ev.collect("all", tmp, None, 0)
            rows = ev.evaluate("all", items, client=FakeClient(script), log=lambda *_: None)
            rep = ev.build_report("all", rows)

            scored = [r for r in rows if r["pred_label"] is not None]
            y_t = [r["true_label"] for r in scored]
            y_p = [r["pred_label"] for r in scored]
            m = rep["metrics"]
            self.assertAlmostEqual(m["accuracy"], accuracy_score(y_t, y_p))
            self.assertAlmostEqual(m["precision"], precision_score(y_t, y_p))
            self.assertAlmostEqual(m["recall_sensitivity"], recall_score(y_t, y_p))
            self.assertAlmostEqual(m["f1"], f1_score(y_t, y_p))
            self.assertEqual(rep["confusion_matrix"]["matrix"], confusion_matrix(y_t, y_p).tolist())
            self.assertEqual(rep["images_total"], 9)
            self.assertEqual(rep["images_without_prediction"], 2)      # None prediction + HTTP 500
            self.assertEqual(rep["failed_cases"], {"false_positive": 1, "false_negative": 1, "no_prediction": 2})
            self.assertAlmostEqual(rep["processing_time_seconds"]["ai"]["mean"], 0.4)

            out = ev.write_outputs(rep, rows, tmp / "out")
            for f in ("metrics.json", "predictions.csv", "failed_cases.csv", "confusion_matrix.png", "report.md"):
                self.assertTrue((out / f).exists(), f)
            failed = (out / "failed_cases.csv").read_text().strip().splitlines()
            self.assertEqual(len(failed) - 1, 4)                         # 1 FP + 1 FN + 2 without prediction

    def test_zero_division_is_safe(self):
        m = ev.metrics_from_counts(0, 0, 0, 0)
        self.assertEqual((m["precision"], m["recall_sensitivity"], m["f1"], m["accuracy"]), (0.0, 0.0, 0.0, 0.0))

    def test_malaria_folder_layout_found(self):
        with tempfile.TemporaryDirectory() as tmp:
            for d in ("Uninfected", "Parasitized"):
                (Path(tmp) / d).mkdir()
                cv2.imwrite(str(Path(tmp) / d / "a.png"), np.zeros((20, 20, 3), np.uint8))
            items = ev.collect("malaria", tmp, None, 0)
            self.assertEqual(sorted(y for _, y in items), [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
