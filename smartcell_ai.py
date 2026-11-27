"""SmartCell Member 3 AI adapter.

Connects Member 3's trained models to the Flask app, as the "AI" stage of

    Frontend -> Flask -> OpenCV (Member 2) -> AI (Member 3) -> Result

Nothing in Member 3's own scripts is modified or re-implemented:

* Malaria  -> `scripts/run_smartcell_pipeline.py` (YOLOv8n `best.pt` locates the red blood
              cells, the fine-tuned CNN classifies each one). It is launched as a worker process,
              exactly as Member 3 designed it, so PyTorch and TensorFlow never share the Flask
              process. Very small images (a single pre-cropped cell) use Member 3's
              `single_cell` mode, which skips YOLO.
* ALL      -> `scripts/leukemia_analyzer.py` (EfficientNetB0 `all_idb_leukemia_best.keras`).
              The model is a single-cell classifier. Small images are classified as one cell.
              Larger microscope fields are cut into cells using Member 2's OpenCV candidate boxes
              and each cell crop is classified.

If a dependency or weight file is missing, `AIUnavailable` is raised with the reason; the app then
returns the OpenCV result with no prediction rather than inventing one.
"""
from __future__ import annotations

import base64
import csv
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(os.environ.get("SMARTCELL_ROOT", Path(__file__).resolve().parent)).resolve()
SCRIPTS = ROOT / "scripts"
MODELS = ROOT / "models"

MALARIA_CNN = MODELS / "malaria_cnn_finetuned_raw_best.keras"
MALARIA_CNN_FALLBACKS = [MODELS / "malaria_mobilenetv2_best.keras", MODELS / "malaria_cnn_best.keras"]
YOLO_WEIGHTS = [ROOT / "results" / "yolo_malaria_run" / "weights" / "best.pt", MODELS / "best.pt"]
ALL_MODEL = MODELS / "all_idb_leukemia_best.keras"
ALL_MODEL_FALLBACK = MODELS / "all_idb_efficientnetb0_best.keras"

# An image whose longer side is at or below this is treated as ONE pre-cropped cell
# (NIH malaria cell crops are ~130-160 px, ALL-IDB2 cell crops are 257 px; full fields are >1000 px).
SINGLE_CELL_MAX_SIDE = 400
MALARIA_TIMEOUT_S = int(os.environ.get("SMARTCELL_MALARIA_TIMEOUT", "300"))
ALL_THRESHOLD = 0.50
ALL_MAX_CELLS = 40            # safety cap on number of OpenCV candidate crops classified per image

DISCLAIMER_MALARIA = (
    "This AI screening result does not confirm or rule out malaria in a patient. "
    "Clinical assessment and appropriate diagnostic testing are required."
)
DISCLAIMER_ALL = (
    "SmartCell ALL screening is an experimental research prototype. It is NOT a clinical diagnostic "
    "device. Final haematological diagnosis requires pathologist microscopy and flow cytometry."
)

_ALL_LOCK = threading.Lock()


class AIUnavailable(RuntimeError):
    """The AI stage cannot run (missing package or weights, or the worker failed)."""


# --------------------------------------------------------------------------------------------
# Availability
# --------------------------------------------------------------------------------------------
def _has(module):
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _first_existing(paths):
    return next((p for p in paths if p.exists()), None)


def ai_status():
    """What is installed / present. Never imports TensorFlow or PyTorch (fast, side-effect free)."""
    deps = {"tensorflow": _has("tensorflow"), "torch": _has("torch"), "ultralytics": _has("ultralytics"),
            "reportlab": _has("reportlab")}
    malaria_cnn = _first_existing([MALARIA_CNN] + MALARIA_CNN_FALLBACKS)
    yolo = _first_existing(YOLO_WEIGHTS)
    all_model = _first_existing([ALL_MODEL, ALL_MODEL_FALLBACK])

    def rel(p):
        return str(p.relative_to(ROOT)).replace("\\", "/") if p else None

    return {
        "dependencies": deps,
        "malaria": {
            "ready": bool(malaria_cnn and yolo and deps["tensorflow"] and deps["torch"] and deps["ultralytics"]),
            "cnn_model": rel(malaria_cnn), "yolo_model": rel(yolo),
            "missing": [n for n, ok in (("tensorflow", deps["tensorflow"]), ("torch", deps["torch"]),
                                         ("ultralytics", deps["ultralytics"]),
                                         ("malaria CNN weights", malaria_cnn), ("YOLO best.pt", yolo)) if not ok],
        },
        "all": {
            "ready": bool(all_model and deps["tensorflow"]),
            "model": rel(all_model),
            "missing": [n for n, ok in (("tensorflow", deps["tensorflow"]), ("ALL model weights", all_model))
                        if not ok],
        },
    }


def _encode_png_b64(path_or_array):
    if isinstance(path_or_array, (str, Path)):
        img = cv2.imread(str(path_or_array))
    else:
        img = path_or_array
    if img is None:
        return None
    ok, buf = cv2.imencode(".png", img)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if ok else None


def _relpath(p):
    try:
        return str(Path(p).resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


# --------------------------------------------------------------------------------------------
# MALARIA  (Member 3: YOLOv8n + CNN)
# --------------------------------------------------------------------------------------------
def run_malaria(image_path, run_dir, image_size):
    """Run Member 3's malaria pipeline on `image_path`; returns the normalised AI result dict."""
    st = ai_status()["malaria"]
    if not st["ready"]:
        raise AIUnavailable("Malaria AI is not ready - missing: " + ", ".join(st["missing"]) + ".")

    w, h = image_size
    single_cell = max(w, h) <= SINGLE_CELL_MAX_SIDE
    input_mode = "single_cell" if single_cell else "full_smear"
    out_dir = Path(run_dir) / "ai_malaria"
    out_dir.mkdir(parents=True, exist_ok=True)
    cnn = _first_existing([MALARIA_CNN] + MALARIA_CNN_FALLBACKS)
    variant = "finetuned_raw" if cnn == MALARIA_CNN else None

    cmd = [os.environ.get("SMARTCELL_PYTHON", sys.executable), "-u", str(SCRIPTS / "run_smartcell_pipeline.py"),
           "--image", str(image_path), "--output-dir", str(out_dir), "--input-mode", input_mode,
           "--crop-mode", "raw", "--yolo-device", os.environ.get("SMARTCELL_YOLO_DEVICE", "0"),
           "--cnn-model", str(cnn)]
    if variant:
        cmd += ["--cnn-variant", variant]
    env = dict(os.environ, SMARTCELL_ROOT=str(ROOT), PYTHONIOENCODING="utf-8")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=MALARIA_TIMEOUT_S, env=env,
                              cwd=str(ROOT))
    except subprocess.TimeoutExpired as exc:
        raise AIUnavailable(f"Malaria AI timed out after {MALARIA_TIMEOUT_S} s.") from exc
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        raise AIUnavailable("Malaria AI worker failed: " + " | ".join(tail))

    stem = Path(image_path).stem
    summary_path = out_dir / f"field_summary_{stem}.json"
    if not summary_path.exists():
        raise AIUnavailable("Malaria AI finished but wrote no summary file.")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    counts = summary.get("counts") or {}
    total = int(counts.get("valid_candidate_rbc_crops") or 0)
    par = int(counts.get("cnn_parasitized_rbc_count") or 0)
    est = (summary.get("parasitemia_estimate") or {}).get("estimated_parasitemia_percent")
    stats = summary.get("confidence_statistics") or {}
    times = summary.get("processing_time_seconds") or {}

    cells = []
    csv_path = out_dir / f"cell_predictions_{stem}.csv"
    if csv_path.exists():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                p_par = float(r["cnn_parasitized_prob"])
                cells.append({
                    "id": i, "label": r["cnn_predicted_class"],
                    "confidence_percent": round(float(r["cnn_confidence"]) * 100, 2),
                    "probability_positive": round(p_par, 4),
                    "box_original": [int(float(r["bbox_x1"])), int(float(r["bbox_y1"])),
                                     int(float(r["bbox_x2"])) - int(float(r["bbox_x1"])),
                                     int(float(r["bbox_y2"])) - int(float(r["bbox_y1"]))],
                    "detector_confidence": round(float(r["yolo_confidence"]), 3),
                })

    if single_cell:
        sc = summary.get("single_cell_result") or {}
        label = sc.get("predicted_class", "Unknown")
        prediction = "parasitized" if label == "Parasitized" else "uninfected"
        confidence = float(sc.get("confidence_percent") or 0.0)
        headline = ("Suspicious for malaria - this cell is classified as parasitized"
                    if prediction == "parasitized" else "No malaria parasite detected in this cell")
        statement = (f"Single-cell AI classification: {label} (confidence {confidence:.2f}%). "
                     "Whole-smear parasitemia is not applicable to a single-cell image.")
        probabilities = {"Parasitized": sc.get("parasitized_prob"), "Uninfected": sc.get("uninfected_prob")}
    elif total <= 0:
        prediction, headline, confidence = "inconclusive", "No reliable result - no red blood cells were detected", 0.0
        statement = "No reliable result is available for this image."
        probabilities = {}
    else:
        pos_mean = (stats.get("cnn_parasitized_confidence") or {}).get("mean")
        neg_mean = (stats.get("cnn_uninfected_confidence") or {}).get("mean")
        if par > 0:
            prediction = "parasitized"
            headline = f"Suspicious for malaria - {par} of {total} red blood cells flagged as parasitized"
            confidence = float(pos_mean or 0.0) * 100
            statement = f"The AI flagged {par} potentially parasitized red blood cells. Estimated parasitemia: {float(est or 0):.2f}%."
        else:
            prediction = "uninfected"
            headline = f"No malaria parasites flagged - {total} red blood cells analysed"
            confidence = float(neg_mean or 0.0) * 100
            statement = "The AI did not flag any potentially parasitized red blood cells in this image."
        probabilities = {}

    ann = out_dir / f"annotated_{stem}.jpg"
    pdf = out_dir / f"SmartCell_Report_{stem}.pdf"
    return {
        "disease": "malaria", "input_mode": input_mode, "prediction": prediction,
        "prediction_label": headline, "confidence": round(confidence, 2), "statement": statement,
        "probabilities": probabilities,
        "cells": cells, "cells_analysed": total if not single_cell else 1,
        "cells_flagged": par, "parasitemia_percent": est,
        "excluded_wbc": counts.get("excluded_wbc_detections", 0),
        "models": {"detector": f"YOLOv8n ({_relpath(_first_existing(YOLO_WEIGHTS))})" if not single_cell else "bypassed (single cell)",
                   "classifier": f"CNN ({_relpath(cnn)})"},
        "timing": {"ai_seconds": round(elapsed, 3), "detector_seconds": times.get("stage1_yolo_detection_and_cropping"),
                   "classifier_seconds": times.get("stage2_cnn_classification")},
        "annotated_image": _encode_png_b64(ann) if ann.exists() else None,
        "artifacts": {"annotated": _relpath(ann) if ann.exists() else None,
                      "summary_json": _relpath(summary_path),
                      "cell_csv": _relpath(csv_path) if csv_path.exists() else None,
                      "pdf_report": _relpath(pdf) if pdf.exists() else None},
        "disclaimer": DISCLAIMER_MALARIA,
    }


# --------------------------------------------------------------------------------------------
# ALL / LEUKEMIA  (Member 3: EfficientNetB0)
# --------------------------------------------------------------------------------------------
def _load_all_module():
    """Import Member 3's leukemia_analyzer lazily (it imports TensorFlow)."""
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    os.environ.setdefault("SMARTCELL_ROOT", str(ROOT))
    import leukemia_analyzer  # noqa: WPS433  (Member 3 module, unmodified)
    if not Path(leukemia_analyzer.MODEL_PATH).exists() and ALL_MODEL_FALLBACK.exists():
        leukemia_analyzer.MODEL_PATH = str(ALL_MODEL_FALLBACK)
    return leukemia_analyzer


def _square_crop(img, box, scale=1.3, min_side=64):
    """Square crop around an OpenCV candidate box (x, y, w, h), clipped to the image."""
    ih, iw = img.shape[:2]
    x, y, bw, bh = box
    side = int(max(bw, bh) * scale)
    side = min(max(side, min_side), min(iw, ih))
    cx, cy = x + bw // 2, y + bh // 2
    x0 = int(np.clip(cx - side // 2, 0, iw - side))
    y0 = int(np.clip(cy - side // 2, 0, ih - side))
    return img[y0:y0 + side, x0:x0 + side], (x0, y0, side, side)


def run_all(image_path, image_bgr, candidate_boxes, run_dir):
    """Run Member 3's ALL classifier. `candidate_boxes` are Member 2's boxes in original pixels."""
    st = ai_status()["all"]
    if not st["ready"]:
        raise AIUnavailable("ALL AI is not ready - missing: " + ", ".join(st["missing"]) + ".")
    try:
        la = _load_all_module()
    except Exception as exc:  # TensorFlow import problems, etc.
        raise AIUnavailable(f"Could not load the ALL analyzer: {type(exc).__name__}: {exc}") from exc

    h, w = image_bgr.shape[:2]
    out_dir = Path(run_dir) / "ai_all"
    out_dir.mkdir(parents=True, exist_ok=True)
    whole_image = max(w, h) <= SINGLE_CELL_MAX_SIDE or not candidate_boxes
    t0 = time.perf_counter()

    try:
        if whole_image:
            with _ALL_LOCK:
                res = la.run_leukemia_analysis(str(image_path), str(out_dir))
            cls = res["classification"]
            blast = bool(cls["is_blast"])
            p_blast = float(cls["probability_lymphoblast"])
            cells = [{"id": 1, "label": cls["predicted_class"], "confidence_percent": cls["confidence_percent"],
                      "probability_positive": round(p_blast, 4), "box_original": [0, 0, w, h]}]
            flagged, analysed = int(blast), 1
            prediction = "lymphoblast" if blast else "normal"
            confidence = float(cls["confidence_percent"])
            headline = ("Suspected lymphoblast (ALL) - this cell is classified as a lymphoblast" if blast
                        else "Normal lymphocyte - no lymphoblast features flagged")
            statement = (f"Single-cell AI classification: {cls['predicted_class']} "
                         f"(confidence {confidence:.2f}%). P(blast)={p_blast:.4f}.")
            artifacts = {"pdf_report": _relpath(out_dir / res["files"]["pdf"]),
                         "summary_json": _relpath(out_dir / res["files"]["json"]),
                         "summary_txt": _relpath(out_dir / res["files"]["txt"])}
            mode = "single_cell"
            model_ms = res["performance"]["inference_time_ms"]
        else:
            mode = "field_of_cells"
            boxes = list(candidate_boxes)[:ALL_MAX_CELLS]
            with _ALL_LOCK:
                model = la.get_leukemia_model()
                crops, regions = [], []
                for box in boxes:
                    crop, region = _square_crop(image_bgr, box)
                    if crop.size == 0:
                        continue
                    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                    # Same preprocessing as Member 3: bilinear resize to 224x224, raw 0-255 floats.
                    crops.append(cv2.resize(rgb, la.IMAGE_SIZE, interpolation=cv2.INTER_LINEAR).astype(np.float32))
                    regions.append(region)
                t_m = time.perf_counter()
                probs = model.predict(np.stack(crops), verbose=0).reshape(-1) if crops else np.array([])
                model_ms = (time.perf_counter() - t_m) * 1000.0
            cells = []
            for i, (p, region) in enumerate(zip(probs, regions), 1):
                p = float(np.clip(p, 0.0, 1.0))
                is_b = p >= ALL_THRESHOLD
                cells.append({"id": i, "label": "Lymphoblast (ALL Leukemia)" if is_b else "Normal Lymphocyte (Healthy)",
                              "confidence_percent": round((p if is_b else 1 - p) * 100, 2),
                              "probability_positive": round(p, 4), "box_original": list(region)})
            analysed = len(cells)
            flagged = sum(1 for c in cells if c["probability_positive"] >= ALL_THRESHOLD)
            if analysed == 0:
                prediction, headline, confidence = "inconclusive", "No reliable result - no cells could be extracted", 0.0
                statement = "No reliable result is available for this image."
            elif flagged:
                prediction = "lymphoblast"
                confidence = max(c["probability_positive"] for c in cells) * 100
                headline = f"Suspected lymphoblasts (ALL) - {flagged} of {analysed} cells flagged"
                statement = (f"The AI flagged {flagged} of {analysed} cells as suspected lymphoblasts. "
                             f"Confidence is the highest blast probability among flagged cells ({confidence:.2f}%).")
            else:
                prediction = "normal"
                confidence = float(np.mean([100 - c["probability_positive"] * 100 for c in cells]))
                headline = f"No lymphoblasts flagged - {analysed} cells analysed"
                statement = (f"The AI did not flag any of {analysed} cells as lymphoblasts. "
                             f"Confidence is the mean normal-lymphocyte probability ({confidence:.2f}%).")
            artifacts = {}
    except AIUnavailable:
        raise
    except Exception as exc:
        raise AIUnavailable(f"ALL AI failed: {type(exc).__name__}: {exc}") from exc

    annotated = None
    if not whole_image:
        vis = image_bgr.copy()
        for c in cells:
            x, y, bw, bh = c["box_original"]
            blast = c["probability_positive"] >= ALL_THRESHOLD
            colour = (0, 0, 255) if blast else (0, 160, 0)
            cv2.rectangle(vis, (x, y), (x + bw, y + bh), colour, max(2, w // 600))
            cv2.putText(vis, f"{c['id']}:{c['probability_positive']:.2f}", (x, max(y - 6, 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, max(0.6, w / 2000), colour, max(1, w // 800))
        ann_path = out_dir / "annotated_ai.png"
        cv2.imwrite(str(ann_path), vis)
        artifacts["annotated"] = _relpath(ann_path)
        annotated = _encode_png_b64(vis)

    return {
        "disease": "all", "input_mode": mode, "prediction": prediction, "prediction_label": headline,
        "confidence": round(float(confidence), 2), "statement": statement,
        "probabilities": {}, "cells": cells, "cells_analysed": analysed, "cells_flagged": flagged,
        "parasitemia_percent": None,
        "models": {"detector": "Member 2 OpenCV candidate boxes" if not whole_image else "none (single cell)",
                   "classifier": f"EfficientNetB0 ({_relpath(Path(la.MODEL_PATH))})"},
        "timing": {"ai_seconds": round(time.perf_counter() - t0, 3), "classifier_ms": round(model_ms, 1)},
        "annotated_image": annotated, "artifacts": artifacts, "disclaimer": DISCLAIMER_ALL,
    }
