"""SmartCell integration tests: Frontend -> Flask -> OpenCV -> AI -> Result.

Run:  python -m unittest tests.test_integration -v      (from the project root)

Test groups (matching the project's testing plan)
  1. FunctionalTests      - does upload / validation work?
  2. ComputerVisionTests  - does OpenCV preprocessing + cell detection work?
  3. AdapterTests         - does Member 3's adapter parse/shape results correctly? (fake model / worker,
                            always runs, no TensorFlow needed - tests the plumbing, NOT the models)
  4. RealModelTests       - do the REAL trained models predict? (skipped unless TensorFlow, PyTorch and
                            Ultralytics are installed and the weight files are present)
  5. IntegrationTests     - does everything work together through the Flask API?
  6. UITests              - does the result page contain / populate every element the script uses?
"""
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import integration_app as ia          # noqa: E402
import smartcell_ai                    # noqa: E402

SAMPLES = ROOT / "data" / "samples"
FRONT = ROOT / "Member4" / "frontend"
MALARIA_CELL = SAMPLES / "malaria" / "img_001.png"      # 136x133  -> single-cell mode
ALL_FIELD = SAMPLES / "all" / "Im001_1.jpg"             # 1712x1368 -> field mode

AI = smartcell_ai.ai_status()
MALARIA_READY, ALL_READY = AI["malaria"]["ready"], AI["all"]["ready"]


NO_FILE = object()


def post(client, module, path=None, data=None, name="img.png", field="bloodImage"):
    payload = None if data is NO_FILE else (data if data is not None else Path(path).read_bytes())
    form = {"screeningType": module} if module is not None else {}
    if payload is not None:
        form[field] = (io.BytesIO(payload), name)
    return client.post("/api/predict", data=form, content_type="multipart/form-data")


def png_bytes(arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


# ------------------------------------------------------------------------------------------
class FunctionalTests(unittest.TestCase):
    def setUp(self):
        self.c = ia.app.test_client()

    def test_upload_valid_image(self):
        r = post(self.c, "malaria", MALARIA_CELL, name="cell.png")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["success"])

    def test_upload_jpg_for_all(self):
        r = post(self.c, "all", ALL_FIELD, name="field.jpg")
        self.assertEqual(r.status_code, 200)

    def test_missing_module_rejected(self):
        self.assertEqual(post(self.c, None, MALARIA_CELL).status_code, 400)

    def test_invalid_module_rejected(self):
        self.assertEqual(post(self.c, "cancer", MALARIA_CELL).status_code, 400)

    def test_missing_file_rejected(self):
        self.assertEqual(post(self.c, "malaria", data=NO_FILE).status_code, 400)

    def test_unsupported_extension_rejected(self):
        self.assertEqual(post(self.c, "malaria", data=b"hello", name="notes.txt").status_code, 400)

    def test_empty_file_rejected(self):
        self.assertEqual(post(self.c, "malaria", data=b"", name="empty.png").status_code, 400)

    def test_corrupt_image_rejected(self):
        self.assertEqual(post(self.c, "malaria", data=b"not an image at all", name="bad.png").status_code, 400)

    def test_tiny_image_rejected(self):
        tiny = png_bytes(np.full((5, 5, 3), 120, np.uint8))
        self.assertEqual(post(self.c, "all", data=tiny, name="tiny.png").status_code, 400)

    def test_oversize_rejected(self):
        big = b"\x00" * (ia.app.config["MAX_CONTENT_LENGTH"] + 1)
        self.assertEqual(post(self.c, "malaria", data=big, name="big.png").status_code, 413)


# ------------------------------------------------------------------------------------------
class ComputerVisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = ia.app.test_client()
        cls.d = post(cls.c, "all", ALL_FIELD, name="field.jpg").get_json()

    def test_candidates_found_with_valid_boxes(self):
        self.assertGreater(self.d["candidate_count"], 0)
        h, w = cv2.imread(str(ALL_FIELD)).shape[:2]
        for cand in self.d["candidates"]:
            x, y, bw, bh = cand["box_original"]
            self.assertTrue(0 <= x < w and 0 <= y < h and bw > 0 and bh > 0)

    def test_annotated_image_is_decodable_png(self):
        uri = self.d["annotated_image"]
        self.assertTrue(uri.startswith("data:image/png;base64,"))
        import base64
        img = cv2.imdecode(np.frombuffer(base64.b64decode(uri.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
        self.assertIsNotNone(img)

    def test_intermediate_artifacts_saved(self):
        for key in ("annotated", "mask", "enhanced"):
            self.assertTrue((ROOT / self.d["artifacts"][key]).exists(), key)

    def test_preprocessing_changes_contrast(self):
        from smartcell.classical import analyze_image
        res = analyze_image(cv2.imread(str(ALL_FIELD)), "x")
        self.assertEqual(res.images["resized"].shape, (512, 512, 3))          # resize
        self.assertEqual(res.images["gray"].shape, (512, 512))                # grayscale
        self.assertEqual(res.images["enhanced"].shape, (512, 512, 3))         # CLAHE (colour, LAB)
        enhanced_gray = cv2.cvtColor(res.images["enhanced"], cv2.COLOR_BGR2GRAY)
        self.assertGreaterEqual(float(enhanced_gray.std()), float(res.images["gray"].std()) * 0.9)
        self.assertFalse(np.array_equal(enhanced_gray, res.images["gray"]))   # contrast was actually changed

    def test_blank_image_gives_no_crash(self):
        blank = png_bytes(np.full((300, 300, 3), 200, np.uint8))
        r = post(self.c, "all", data=blank, name="blank.png")
        self.assertEqual(r.status_code, 200)


# ------------------------------------------------------------------------------------------
def _fake_malaria_run(out_dir, stem, single_cell, n_total=6, n_par=2):
    """Write the same files Member 3's run_smartcell_pipeline.py writes."""
    out_dir = Path(out_dir)
    cv2.imwrite(str(out_dir / f"annotated_{stem}.jpg"), np.full((80, 80, 3), 128, np.uint8))
    if single_cell:
        summary = {"input_mode": "single_cell",
                   "single_cell_result": {"predicted_class": "Parasitized", "confidence_percent": 91.5,
                                          "parasitized_prob": 0.915, "uninfected_prob": 0.085},
                   "counts": {"valid_candidate_rbc_crops": 1, "cnn_parasitized_rbc_count": 1},
                   "parasitemia_estimate": {"estimated_parasitemia_percent": None},
                   "confidence_statistics": {}, "processing_time_seconds": {"total_pipeline_seconds": 0.4}}
        rows = []
    else:
        summary = {"input_mode": "full_smear", "single_cell_result": None,
                   "counts": {"valid_candidate_rbc_crops": n_total, "cnn_parasitized_rbc_count": n_par,
                              "excluded_wbc_detections": 1},
                   "parasitemia_estimate": {"estimated_parasitemia_percent": 100.0 * n_par / n_total if n_total else None},
                   "confidence_statistics": {"cnn_parasitized_confidence": {"mean": 0.9},
                                             "cnn_uninfected_confidence": {"mean": 0.97}},
                   "processing_time_seconds": {"stage1_yolo_detection_and_cropping": 1.2,
                                               "stage2_cnn_classification": 0.8, "total_pipeline_seconds": 2.0}}
        rows = [(i, i < n_par) for i in range(n_total)]
    (out_dir / f"field_summary_{stem}.json").write_text(json.dumps(summary))
    with open(out_dir / f"cell_predictions_{stem}.csv", "w", newline="") as f:
        f.write("crop_id,bbox_x1,bbox_y1,bbox_x2,bbox_y2,yolo_confidence,cnn_predicted_class,cnn_confidence,cnn_parasitized_prob\n")
        for i, par in rows:
            f.write(f"c{i},{10*i},{10*i},{10*i+30},{10*i+30},0.9,{'Parasitized' if par else 'Uninfected'},"
                    f"{0.9 if par else 0.97},{0.9 if par else 0.03}\n")


class _FakeLeukemiaModel:
    """Predicts blast for crops whose mean red channel is high; deterministic stand-in for the CNN."""
    def predict(self, batch, verbose=0):
        return np.array([[1.0 if b[..., 0].mean() > 150 else 0.05] for b in batch], dtype=np.float32)


class _FakeLeukemiaModule:
    IMAGE_SIZE = (224, 224)
    MODEL_PATH = str(ROOT / "models" / "all_idb_leukemia_best.keras")
    get_leukemia_model = staticmethod(lambda: _FakeLeukemiaModel())


class AdapterTests(unittest.TestCase):
    """Plumbing of smartcell_ai with fake model/worker. Does NOT validate the trained models."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        ready = {"dependencies": {}, "malaria": {"ready": True, "missing": []}, "all": {"ready": True, "missing": []}}
        p = mock.patch.object(smartcell_ai, "ai_status", return_value=ready)
        p.start(); self.addCleanup(p.stop)

    def _run_malaria(self, size, single_cell, **kw):
        img = self.run_dir / "input.png"
        cv2.imwrite(str(img), np.zeros((size[1], size[0], 3), np.uint8) + 90)

        def fake_run(cmd, **_):
            out = Path(cmd[cmd.index("--output-dir") + 1])
            mode = cmd[cmd.index("--input-mode") + 1]
            self.assertEqual(mode, "single_cell" if single_cell else "full_smear")
            _fake_malaria_run(out, "input", single_cell, **kw)
            return subprocess.CompletedProcess(cmd, 0, "", "")

        with mock.patch.object(smartcell_ai.subprocess, "run", side_effect=fake_run):
            return smartcell_ai.run_malaria(img, self.run_dir, size)

    def test_malaria_single_cell_mode_selected_for_small_image(self):
        r = self._run_malaria((136, 133), True)
        self.assertEqual((r["prediction"], r["input_mode"]), ("parasitized", "single_cell"))
        self.assertAlmostEqual(r["confidence"], 91.5)

    def test_malaria_full_smear_positive(self):
        r = self._run_malaria((1600, 1200), False, n_total=6, n_par=2)
        self.assertEqual(r["prediction"], "parasitized")
        self.assertEqual((r["cells_analysed"], r["cells_flagged"], len(r["cells"])), (6, 2, 6))
        self.assertAlmostEqual(r["parasitemia_percent"], 33.333, places=2)
        self.assertAlmostEqual(r["confidence"], 90.0)
        self.assertTrue(r["annotated_image"].startswith("data:image/png"))

    def test_malaria_full_smear_negative(self):
        r = self._run_malaria((1600, 1200), False, n_total=5, n_par=0)
        self.assertEqual(r["prediction"], "uninfected")
        self.assertAlmostEqual(r["confidence"], 97.0)

    def test_malaria_no_cells_is_inconclusive(self):
        r = self._run_malaria((1600, 1200), False, n_total=0, n_par=0)
        self.assertEqual((r["prediction"], r["confidence"]), ("inconclusive", 0.0))

    def test_malaria_worker_failure_raises_unavailable(self):
        img = self.run_dir / "input.png"
        cv2.imwrite(str(img), np.zeros((900, 900, 3), np.uint8) + 90)
        bad = subprocess.CompletedProcess([], 1, "", "Traceback...\nValueError: boom")
        with mock.patch.object(smartcell_ai.subprocess, "run", return_value=bad):
            with self.assertRaises(smartcell_ai.AIUnavailable) as ctx:
                smartcell_ai.run_malaria(img, self.run_dir, (900, 900))
        self.assertIn("boom", str(ctx.exception))

    def test_all_field_mode_classifies_each_opencv_crop(self):
        field = np.zeros((1000, 1400, 3), np.uint8) + 60
        field[100:300, 100:300, 2] = 220            # red-channel-high region (BGR index 2) -> fake blast
        img = self.run_dir / "input.png"
        cv2.imwrite(str(img), field)
        boxes = [(100, 100, 200, 200), (700, 500, 200, 200)]
        with mock.patch.object(smartcell_ai, "_load_all_module", return_value=_FakeLeukemiaModule):
            r = smartcell_ai.run_all(img, field, boxes, self.run_dir)
        self.assertEqual(r["input_mode"], "field_of_cells")
        self.assertEqual((r["cells_analysed"], r["cells_flagged"]), (2, 1))
        self.assertEqual(r["prediction"], "lymphoblast")
        self.assertTrue(r["cells"][0]["probability_positive"] >= 0.5 > r["cells"][1]["probability_positive"])
        self.assertTrue(r["annotated_image"].startswith("data:image/png"))

    def test_all_field_mode_no_blast(self):
        field = np.zeros((1000, 1400, 3), np.uint8) + 60
        img = self.run_dir / "input.png"
        cv2.imwrite(str(img), field)
        with mock.patch.object(smartcell_ai, "_load_all_module", return_value=_FakeLeukemiaModule):
            r = smartcell_ai.run_all(img, field, [(100, 100, 200, 200)], self.run_dir)
        self.assertEqual((r["prediction"], r["cells_flagged"]), ("normal", 0))

    def test_square_crop_stays_inside_image(self):
        img = np.zeros((300, 400, 3), np.uint8)
        for box in [(0, 0, 50, 40), (380, 280, 60, 60), (150, 100, 500, 500)]:
            crop, (x, y, w, h) = smartcell_ai._square_crop(img, box)
            self.assertTrue(x >= 0 and y >= 0 and x + w <= 400 and y + h <= 300)
            self.assertEqual(crop.shape[:2], (h, w))

    def test_missing_dependency_raises_unavailable(self):
        not_ready = {"dependencies": {}, "malaria": {"ready": False, "missing": ["tensorflow"]},
                     "all": {"ready": False, "missing": ["tensorflow"]}}
        with mock.patch.object(smartcell_ai, "ai_status", return_value=not_ready):
            with self.assertRaises(smartcell_ai.AIUnavailable):
                smartcell_ai.run_all("x.png", np.zeros((9, 9, 3), np.uint8), [], self.run_dir)


# ------------------------------------------------------------------------------------------
class RealModelTests(unittest.TestCase):
    """Uses the actual trained weights. Skipped (with a reason) when the environment cannot run them."""

    def setUp(self):
        self.c = ia.app.test_client()

    @unittest.skipUnless(MALARIA_READY, f"Malaria AI not ready: {AI['malaria']['missing']}")
    def test_malaria_single_cell_predicts(self):
        d = post(self.c, "malaria", MALARIA_CELL, name="cell.png").get_json()
        self.assertEqual(d["analysis_type"], "ai_screening", d.get("ai_error"))
        self.assertIn(d["prediction"], {"parasitized", "uninfected"})
        self.assertTrue(0.0 <= d["confidence"] <= 100.0)

    @unittest.skipUnless(ALL_READY, f"ALL AI not ready: {AI['all']['missing']}")
    def test_all_single_cell_predicts(self):
        cell = cv2.imread(str(ALL_FIELD))[400:657, 600:857]            # 257x257 crop, like ALL-IDB2
        d = post(self.c, "all", data=png_bytes(cell), name="cell.png").get_json()
        self.assertEqual(d["analysis_type"], "ai_screening", d.get("ai_error"))
        self.assertIn(d["prediction"], {"lymphoblast", "normal"})
        self.assertTrue(0.0 <= d["confidence"] <= 100.0)

    @unittest.skipUnless(ALL_READY, f"ALL AI not ready: {AI['all']['missing']}")
    def test_all_field_predicts(self):
        d = post(self.c, "all", ALL_FIELD, name="field.jpg").get_json()
        self.assertEqual(d["analysis_type"], "ai_screening", d.get("ai_error"))
        self.assertGreater(d["ai_result"]["cells_analysed"], 0)

    @unittest.skipUnless(ALL_READY, f"ALL AI not ready: {AI['all']['missing']}")
    def test_all_prediction_is_deterministic(self):
        cell = png_bytes(cv2.imread(str(ALL_FIELD))[400:657, 600:857])
        a = post(self.c, "all", data=cell, name="c.png").get_json()["confidence"]
        b = post(self.c, "all", data=cell, name="c.png").get_json()["confidence"]
        self.assertEqual(a, b)


# ------------------------------------------------------------------------------------------
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.c = ia.app.test_client()

    def test_health_reports_ai_readiness(self):
        d = self.c.get("/api/health").get_json()
        self.assertIn("malaria", d["ai"])
        self.assertIn("all", d["ai"])
        self.assertTrue(d["ai"]["all"]["model"].endswith(".keras"))

    def test_weights_in_expected_locations(self):
        for rel in ("models/malaria_cnn_finetuned_raw_best.keras", "models/all_idb_leukemia_best.keras",
                    "results/yolo_malaria_run/weights/best.pt"):
            self.assertTrue((ROOT / rel).stat().st_size > 1_000_000, rel)

    def test_ai_result_flows_to_response(self):
        fake = {"disease": "all", "input_mode": "single_cell", "prediction": "lymphoblast",
                "prediction_label": "Suspected lymphoblast", "confidence": 93.2, "statement": "s",
                "probabilities": {}, "cells": [], "cells_analysed": 1, "cells_flagged": 1,
                "parasitemia_percent": None, "models": {"detector": "none", "classifier": "fake"},
                "timing": {}, "annotated_image": "data:image/png;base64,AAAA", "artifacts": {},
                "disclaimer": "Research use only."}
        with mock.patch.object(smartcell_ai, "run_all", return_value=fake):
            d = post(self.c, "all", ALL_FIELD, name="f.jpg").get_json()
        self.assertEqual((d["analysis_type"], d["prediction"], d["confidence"]), ("ai_screening", "lymphoblast", 93.2))
        self.assertIn("Research use only.", d["medical_notice"])
        self.assertEqual(d["ai_annotated_image"], "data:image/png;base64,AAAA")
        self.assertEqual(set(d["processing_time"]), {"opencv_seconds", "ai_seconds", "total_seconds"})
        self.assertGreater(d["candidate_count"], 0)                      # OpenCV stage still ran

    def test_ai_failure_degrades_without_fabricating_prediction(self):
        with mock.patch.object(smartcell_ai, "run_malaria", side_effect=smartcell_ai.AIUnavailable("worker died")):
            d = post(self.c, "malaria", MALARIA_CELL, name="c.png").get_json()
        self.assertTrue(d["success"])
        self.assertIsNone(d["prediction"])
        self.assertIsNone(d["confidence"])
        self.assertIn("worker died", d["deep_learning_status"])

    def test_unexpected_ai_crash_does_not_500(self):
        with mock.patch.object(smartcell_ai, "run_all", side_effect=RuntimeError("kaput")):
            r = post(self.c, "all", ALL_FIELD, name="f.jpg")
        self.assertEqual(r.status_code, 200)
        self.assertIsNone(r.get_json()["prediction"])

    def test_run_artifacts_persisted(self):
        d = post(self.c, "all", ALL_FIELD, name="f.jpg").get_json()
        saved = json.loads((ROOT / "results" / "integrated_runs" / d["run_id"] / "result.json").read_text())
        self.assertNotIn("ai_annotated_image", saved)
        self.assertEqual(saved["run_id"], d["run_id"])

    @unittest.skipUnless(ALL_READY and MALARIA_READY, "full AI stack not installed")
    def test_full_stack_end_to_end(self):
        for module, path in (("malaria", MALARIA_CELL), ("all", ALL_FIELD)):
            d = post(self.c, module, path, name=path.name).get_json()
            self.assertEqual(d["analysis_type"], "ai_screening", d.get("ai_error"))


# ------------------------------------------------------------------------------------------
class UITests(unittest.TestCase):
    """Static checks that the result page and script agree (no browser needed)."""

    @classmethod
    def setUpClass(cls):
        cls.result = (FRONT / "result.html").read_text(encoding="utf-8")
        cls.upload = (FRONT / "upload.html").read_text(encoding="utf-8")
        cls.js = (FRONT / "script.js").read_text(encoding="utf-8")

    def test_every_element_id_used_by_script_exists(self):
        ids_in_html = set(re.findall(r'id="([^"]+)"', self.result + self.upload))
        used = set(re.findall(r'getElementById\("([^"]+)"\)', self.js))
        self.assertEqual(sorted(used - ids_in_html), [])

    def test_pages_served(self):
        c = ia.app.test_client()
        for url in ("/", "/upload", "/result", "/static/script.js", "/static/style.css"):
            self.assertEqual(c.get(url).status_code, 200, url)

    def test_result_page_has_result_confidence_disclaimer_sections(self):
        for needle in ('id="aiHeadline"', 'id="aiConfidence"', 'id="disclaimerDetail"', "not a diagnostic device",
                       'id="pipelineSteps"'):
            self.assertIn(needle, self.result)

    def test_script_has_no_syntax_errors(self):
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        r = subprocess.run([node, "--check", str(FRONT / "script.js")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_result_rendering_with_node_dom_stub(self):
        """Executes script.js against a tiny DOM stub with a real API payload and checks the rendered values."""
        import shutil
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        fake = {"disease": "malaria", "input_mode": "full_smear", "prediction": "parasitized",
                "prediction_label": "Suspicious for malaria - 2 of 6 red blood cells flagged as parasitized",
                "confidence": 90.0, "statement": "s", "cells_analysed": 6, "cells_flagged": 2,
                "parasitemia_percent": 33.33, "models": {"detector": "YOLOv8n", "classifier": "CNN"},
                "annotated_image": None}
        payload = {"module": "Malaria screening", "filename": "x.png", "candidate_count": 3,
                   "original_dimensions": {"width": 10, "height": 10}, "polarity": "inverted",
                   "prediction": "parasitized", "prediction_label": fake["prediction_label"], "confidence": 90.0,
                   "message": "m", "deep_learning_status": "ok", "method": "meth", "candidates": [],
                   "ai_result": fake, "ai_annotated_image": "data:image/png;base64,AA",
                   "processing_time": {"opencv_seconds": 0.1, "ai_seconds": 2.0}, "medical_notice": "Notice text"}
        ids = sorted(set(re.findall(r'id="([^"]+)"', self.result)))
        harness = f"""
const els = {{}};
const ids = {json.dumps(ids)};
ids.forEach(id => els[id] = {{ id, textContent: '', hidden: false, src: '', alt: '', children: [],
  replaceChildren() {{ this.children = []; }}, appendChild(c) {{ this.children.push(c); }} }});
global.sessionStorage = {{ getItem: () => {json.dumps(json.dumps(payload))} }};
let ready; global.document = {{ addEventListener: (_, f) => ready = f, getElementById: id => els[id] || null,
  createElement: () => ({{ textContent: '', appendChild(){{}} , children: [] }}) }};
global.window = {{}};
require({json.dumps(str(FRONT / "script.js"))});
ready();
console.log(JSON.stringify({{ headline: els.aiHeadline.textContent, conf: els.aiConfidence.textContent,
  cells: els.aiCells.textContent, flagged: els.aiFlagged.textContent, extra: els.aiExtra.textContent,
  cardHidden: els.aiResultCard.hidden, imgHidden: els.aiImageCard.hidden, steps: els.pipelineSteps.children.length,
  disc: els.disclaimerDetail.textContent, cls: els.aiClassification.textContent }}));
"""
        r = subprocess.run([node, "-e", harness], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual(out["conf"], "90.00%")
        self.assertEqual(str(out["cells"]), "6")
        self.assertEqual(str(out["flagged"]), "2")
        self.assertEqual(out["extra"], "33.33%")
        self.assertFalse(out["cardHidden"])
        self.assertFalse(out["imgHidden"])
        self.assertEqual(out["steps"], 7)
        self.assertEqual(out["disc"], "Notice text")
        self.assertEqual(out["cls"], "Parasitized")


if __name__ == "__main__":
    unittest.main(verbosity=2)
