"""Regression tests: the refactored classical pipeline must reproduce Member 2's original
Week-2 evaluation reports (results/classical/week2/evaluation/*/evaluation_report.csv).

Run:  python -m unittest discover -s tests -v
"""
import csv
import tempfile
import unittest
from pathlib import Path

import cv2

from smartcell import paths
from smartcell.classical import analyze_image, run_folder


def _rows(csv_path):
    with open(csv_path, newline="") as f:
        return [tuple(r[:10]) for r in list(csv.reader(f))[1:]]   # everything except crop_path


class ClassicalRegression(unittest.TestCase):
    def _check(self, dataset):
        src = paths.SAMPLES_DIR / dataset
        baseline = paths.CLASSICAL_RESULTS_DIR / "week2" / "evaluation" / dataset / "evaluation_report.csv"
        self.assertTrue(src.exists() and baseline.exists(), "sample data / baseline missing")
        with tempfile.TemporaryDirectory() as tmp:
            run_folder(src, tmp, save_intermediates=False, log=lambda *_: None)
            self.assertEqual(_rows(baseline), _rows(Path(tmp) / "evaluation_report.csv"))

    def test_malaria_matches_member2_baseline(self):
        self._check("malaria")

    def test_all_matches_member2_baseline(self):
        self._check("all")


class AnalyzeImageApi(unittest.TestCase):
    def test_boxes_map_back_to_original_resolution(self):
        img = cv2.imread(str(paths.SAMPLES_DIR / "all" / "Im001_1.jpg"))
        res = analyze_image(img, "Im001_1.jpg")
        h, w = img.shape[:2]
        self.assertGreater(len(res.candidates), 0)
        for x, y, bw, bh in res.boxes_original():
            self.assertTrue(0 <= x < w and 0 <= y < h and bw > 0 and bh > 0)

    def test_blank_image_has_no_candidates(self):
        blank = cv2.imread(str(paths.SAMPLES_DIR / "all" / "Im001_1.jpg")) * 0 + 255
        self.assertEqual(len(analyze_image(blank).candidates), 0)


if __name__ == "__main__":
    unittest.main()
