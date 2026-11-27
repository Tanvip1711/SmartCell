
"""SmartCell unified Flask integration app.

Frontend -> Flask -> OpenCV -> AI -> Result -> Downloadable PDF report.
Academic research prototype only; not a clinical diagnostic device.
"""

from __future__ import annotations
from cell_image_validator import (
    validate_cell_image,
    CellValidatorUnavailable
)
import base64
import io
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent
FRONTEND = ROOT / "Member4" / "frontend"
STATIC = FRONTEND
RUNS = ROOT / "results" / "integrated_runs"
RUNS.mkdir(parents=True, exist_ok=True)

app = Flask(
    __name__,
    template_folder=str(FRONTEND),
    static_folder=str(STATIC),
    static_url_path="/static"
)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

ALLOWED = {
    ".jpg", ".jpeg", ".png", ".webp",
    ".bmp", ".tif", ".tiff"
}

import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import smartcell_ai


def model_inventory():
    """Check whether the trained Member 3 models are present."""

    models = ROOT / "models"

    malaria = [
        models / "malaria_cnn_finetuned_raw_best.keras",
        models / "malaria_mobilenetv2_best.keras",
        models / "malaria_cnn_best.keras",
    ]

    yolo = [
        ROOT / "results" / "yolo_malaria_run" / "weights" / "best.pt",
        models / "best.pt",
    ]

    all_model = [
        models / "all_idb_leukemia_best.keras",
        models / "all_idb_efficientnetb0_best.keras",
    ]

    return {
        "malaria_cnn": next(
            (str(p.relative_to(ROOT)) for p in malaria if p.exists()),
            None
        ),
        "malaria_yolo": next(
            (str(p.relative_to(ROOT)) for p in yolo if p.exists()),
            None
        ),
        "all_classifier": next(
            (str(p.relative_to(ROOT)) for p in all_model if p.exists()),
            None
        ),
    }


def analyze_classical(image_bgr, filename, run_dir):
    """Run Member 2's existing classical computer-vision pipeline."""

    from smartcell.classical import analyze_image

    result = analyze_image(image_bgr, filename)

    annotated_path = run_dir / "annotated.png"
    mask_path = run_dir / "segmentation_mask.png"
    enhanced_path = run_dir / "contrast_enhanced.png"

    cv2.imwrite(str(annotated_path), result.annotated)
    cv2.imwrite(str(mask_path), result.images["selected_mask"])
    cv2.imwrite(str(enhanced_path), result.images["enhanced"])

    ok, encoded = cv2.imencode(".png", result.annotated)

    annotated_b64 = (
        base64.b64encode(encoded.tobytes()).decode("ascii")
        if ok else None
    )

    candidates = []

    for i, (candidate, original_box) in enumerate(
        zip(result.candidates, result.boxes_original()), 1
    ):
        item = candidate.as_dict()
        item.update({
            "id": i,
            "box_original": list(original_box)
        })
        candidates.append(item)

    return {
        "candidate_count": len(candidates),
        "polarity": result.polarity,
        "candidates": candidates,
        "annotated_image": (
            "data:image/png;base64," + annotated_b64
            if annotated_b64 else None
        ),
        "artifacts": {
            "annotated": str(annotated_path.relative_to(ROOT)).replace("\\", "/"),
            "mask": str(mask_path.relative_to(ROOT)).replace("\\", "/"),
            "enhanced": str(enhanced_path.relative_to(ROOT)).replace("\\", "/"),
        },
        "method": (
            "Member 2 computer-vision pipeline: resize, grayscale, "
            "Gaussian blur, CLAHE, Otsu segmentation, contour detection "
            "and shape filtering."
        ),
    }





@app.get("/")
def home():
    return render_template("index.html")


@app.get("/upload")
def upload_page():
    return render_template("upload.html")


@app.get("/result")
def result_page():
    return render_template("result.html")


@app.get("/project-report")
def project_report():
    report = ROOT / "Member1" / "image analysis report.pdf"

    if not report.exists():
        return "Member 1 image analysis report is not present in this package.", 404

    return send_file(
        report,
        as_attachment=False,
        download_name="SmartCell_Member1_Image_Analysis_Report.pdf"
    )


@app.get("/api/health")
def health():
    weights = model_inventory()

    return jsonify({
        "success": True,
        "application": "SmartCell Unified Research Prototype",
        "frontend": "Member 4",
        "classical_pipeline": "Member 2",
        "deep_learning_scripts": "Member 3",
        "imaging_study": "Member 1",
        "model_weights": weights,
        "deep_learning_ready": any(weights.values()),
        "ai": smartcell_ai.ai_status(),
    })


@app.get("/api/report/<run_id>")
def download_analysis_report(run_id):
    """Generate and download the PDF report for one analysis."""

    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", run_id):
        return jsonify({"error": "Invalid report ID."}), 400

    run_dir = (RUNS / run_id).resolve()

    if run_dir.parent != RUNS.resolve():
        return jsonify({"error": "Invalid report location."}), 400

    result_file = run_dir / "result.json"

    if not result_file.is_file():
        return jsonify({
            "error": "Report not found. Please perform the analysis again."
        }), 404

    try:
        from reportlab.lib import colors
        from reportlab.lib.enums import TA_CENTER
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import mm
        from reportlab.platypus import (
            SimpleDocTemplate,
            Paragraph,
            Spacer,
            Table,
            TableStyle
        )

        data = json.loads(result_file.read_text(encoding="utf-8"))

        buffer = io.BytesIO()

        styles = getSampleStyleSheet()

        styles.add(ParagraphStyle(
            name="SmartCellTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            fontSize=20,
            leading=25,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=8
        ))

        styles.add(ParagraphStyle(
            name="SmartCellSection",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17365D"),
            spaceBefore=12,
            spaceAfter=6
        ))

        def safe(value):
            if value is None:
                value = "Not available"
            return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

        def display(value):
            if value is None:
                return "Not available"
            return str(value)

        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            rightMargin=18 * mm,
            leftMargin=18 * mm,
            topMargin=18 * mm,
            bottomMargin=18 * mm
        )

        story = []

        story.append(Paragraph(
            "SmartCELL Analysis Report",
            styles["SmartCellTitle"]
        ))

        story.append(Paragraph(
            "AI-Assisted Blood Cell Screening Research Prototype",
            styles["Normal"]
        ))

        story.append(Spacer(1, 12))

        dimensions = data.get("original_dimensions") or {}

        dimension_text = (
            f"{dimensions.get('width', 'N/A')} x "
            f"{dimensions.get('height', 'N/A')}"
        )

        story.append(Paragraph(
            "1. Sample Information",
            styles["SmartCellSection"]
        ))

        sample_rows = [
            ["Field", "Result"],
            ["Report ID", safe(run_id)],
            ["Date and time", safe(data.get("timestamp"))],
            ["Uploaded file", safe(data.get("filename"))],
            ["Screening module", safe(data.get("module"))],
            ["Image dimensions", safe(dimension_text)],
            ["File size", safe(data.get("file_size_bytes")) + " bytes"],
        ]

        sample_table = Table(
            sample_rows,
            colWidths=[55 * mm, 110 * mm]
        )

        sample_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))

        story.append(sample_table)

        ai = data.get("ai_result") or {}

        confidence = data.get("confidence")
        confidence_text = (
            f"{confidence}%"
            if confidence is not None
            else "Not available"
        )

        story.append(Paragraph(
            "2. Screening Results",
            styles["SmartCellSection"]
        ))

        result_rows = [
            ["Field", "Result"],
            ["AI prediction", safe(data.get("prediction_label"))],
            ["Confidence", safe(confidence_text)],
            ["Candidate regions", safe(data.get("candidate_count"))],
            ["Cells analysed", safe(ai.get("cells_analysed"))],
            ["Cells flagged", safe(ai.get("cells_flagged"))],
            ["Analysis type", safe(data.get("analysis_type"))],
            ["AI status", safe(data.get("deep_learning_status"))],
        ]

        result_table = Table(
            result_rows,
            colWidths=[55 * mm, 110 * mm]
        )

        result_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("PADDING", (0, 0), (-1, -1), 7),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))

        story.append(result_table)

        timing = data.get("processing_time") or {}

        story.append(Paragraph(
            "3. Processing Information",
            styles["SmartCellSection"]
        ))

        story.append(Paragraph(
            "OpenCV processing time: "
            + safe(timing.get("opencv_seconds"))
            + " seconds",
            styles["Normal"]
        ))

        story.append(Paragraph(
            "AI processing time: "
            + safe(timing.get("ai_seconds"))
            + " seconds",
            styles["Normal"]
        ))

        story.append(Paragraph(
            "Total processing time: "
            + safe(timing.get("total_seconds"))
            + " seconds",
            styles["Normal"]
        ))

        story.append(Paragraph(
            "4. Methodology",
            styles["SmartCellSection"]
        ))

        story.append(Paragraph(
            safe(data.get("method")),
            styles["Normal"]
        ))

        story.append(Paragraph(
            "5. AI Result Details",
            styles["SmartCellSection"]
        ))

        story.append(Paragraph(
            safe(ai.get("statement") or data.get("message")),
            styles["Normal"]
        ))

        story.append(Paragraph(
            "6. Important Disclaimer",
            styles["SmartCellSection"]
        ))

        story.append(Paragraph(
            "SmartCELL is an academic research prototype and is not a "
            "clinical diagnostic device. AI screening results and candidate "
            "detection must not be used to make diagnosis or treatment "
            "decisions. Clinical assessment by qualified medical "
            "professionals is required.",
            styles["Normal"]
        ))

        doc.build(story)
        buffer.seek(0)

        return send_file(
            buffer,
            mimetype="application/pdf",
            as_attachment=True,
            download_name=f"SmartCell_Report_{run_id}.pdf"
        )

    except Exception:
        app.logger.exception("Could not generate analysis PDF")

        return jsonify({
            "error": "Could not generate the PDF report."
        }), 500


@app.post("/api/predict")
def predict():
    file = request.files.get("bloodImage")

    screening_type = (
        request.form.get("screeningType") or ""
    ).strip().lower()

    if screening_type not in {"malaria", "all"}:
        return jsonify({
            "error": "Choose either Malaria screening or ALL screening."
        }), 400

    if file is None or not file.filename:
        return jsonify({
            "error": "Please select a microscopy image."
        }), 400

    filename = secure_filename(file.filename)
    suffix = Path(filename).suffix.lower()

    if suffix not in ALLOWED:
        return jsonify({
            "error": "Unsupported image format. Use JPG, PNG, WEBP, BMP or TIFF."
        }), 400

    raw = file.read()

    if not raw:
        return jsonify({
            "error": "The uploaded file is empty."
        }), 400

    if len(raw) > app.config["MAX_CONTENT_LENGTH"]:
        return jsonify({
            "error": "The image must be smaller than 10 MB."
        }), 413

    arr = np.frombuffer(raw, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)

    if image is None:
        return jsonify({
            "error": "The image could not be decoded. Please upload a valid image."
        }), 400

    h, w = image.shape[:2]

    if w < 64 or h < 64:
        return jsonify({
            "error": "Image dimensions are too small for microscopy analysis."
        }), 400

    
    # Validate that the uploaded image is a blood-cell microscopy image.
    try:
        validation = validate_cell_image(image)

        app.logger.info(
            "Cell validation: %s | Probability: %.4f | Threshold: %.4f",
            validation["label"],
            validation["cell_probability"],
            validation["threshold"]
        )

        if not validation["accepted"]:
            return jsonify({
                "error": validation["message"],
                "validation_failed": True,
                "validation": validation
            }), 400

    except CellValidatorUnavailable as exc:
        app.logger.exception("Cell validation model unavailable")

        return jsonify({
            "error": "Blood-cell image validation is unavailable. Analysis stopped.",
            "details": str(exc)
        }), 503

    except Exception as exc:
        app.logger.exception("Cell validation failed")

        return jsonify({
            "error": "Could not validate the uploaded image.",
            "details": str(exc)
        }), 500

    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )

    run_dir = RUNS / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    input_path = run_dir / ("input" + suffix)
    input_path.write_bytes(raw)

    t_start = time.perf_counter()

    try:
        classical = analyze_classical(image, filename, run_dir)

    except Exception as exc:
        app.logger.exception("Classical image analysis failed")

        return jsonify({
            "error": f"Image processing failed: {exc}"
        }), 500

   

    t_cv = time.perf_counter() - t_start

    weights = model_inventory()

    module_label = (
        "Malaria screening"
        if screening_type == "malaria"
        else "Acute Lymphoblastic Leukemia (ALL) screening"
    )

    # Member 3 AI stage.
    ai = None
    ai_error = None

    t_ai0 = time.perf_counter()

    try:
        if screening_type == "malaria":
            ai = smartcell_ai.run_malaria(
                input_path,
                run_dir,
                (w, h)
            )
        else:
            boxes = [
                tuple(c["box_original"])
                for c in classical["candidates"]
            ]

            ai = smartcell_ai.run_all(
                input_path,
                image,
                boxes,
                run_dir
            )

    except smartcell_ai.AIUnavailable as exc:
        ai_error = str(exc)
        app.logger.warning("AI stage unavailable: %s", exc)

    except Exception as exc:
        ai_error = f"{type(exc).__name__}: {exc}"
        app.logger.exception("AI stage crashed")

    t_ai = time.perf_counter() - t_ai0

    timing = {
        "opencv_seconds": round(t_cv, 3),
        "ai_seconds": round(t_ai, 3),
        "total_seconds": round(time.perf_counter() - t_start, 3)
    }

    notice = (
        "Academic research prototype only. AI screening output is not "
        "a diagnosis and must not guide treatment."
    )

    if ai:
        ai_status = (
            "AI screening completed with "
            + ai["models"]["classifier"]
            + "."
        )

        prediction = ai["prediction"]
        prediction_label = ai["prediction_label"]
        confidence = ai["confidence"]
        message = ai["statement"]
        analysis_type = "ai_screening"

        notice = ai["disclaimer"] + " " + notice

    else:
        ai_status = "AI screening could not run: " + str(ai_error)

        prediction = None
        prediction_label = "No disease classification generated"
        confidence = None

        message = (
            "Image processed with OpenCV. Candidate regions are shown "
            "below; no AI result is available."
        )

        analysis_type = "classical_candidate_detection"

    payload = {
        "success": True,
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "screeningType": screening_type,
        "module": module_label,
        "filename": filename,
        "original_dimensions": {
            "width": w,
            "height": h
        },
        "file_size_bytes": len(raw),
        "message": message,
        "analysis_type": analysis_type,
        "prediction": prediction,
        "prediction_label": prediction_label,
        "confidence": confidence,
        "candidate_count": classical["candidate_count"],
        "polarity": classical["polarity"],
        "method": classical["method"],
        "candidates": classical["candidates"],
        "annotated_image": classical["annotated_image"],
        "artifacts": classical["artifacts"],
        "ai_result": (
            {k: v for k, v in ai.items() if k != "annotated_image"}
            if ai else None
        ),
        "ai_annotated_image": (
            ai["annotated_image"] if ai else None
        ),
        "ai_error": ai_error,
        "processing_time": timing,
        "deep_learning_status": ai_status,
        "available_models": weights,
        "medical_notice": notice,
    }

    # Store the result for the downloadable PDF report.
    result_to_save = {
        k: v for k, v in payload.items()
        if k not in ("annotated_image", "ai_annotated_image")
    }

    (run_dir / "result.json").write_text(
        json.dumps(result_to_save, indent=2),
        encoding="utf-8"
    )

    return jsonify(payload)


if __name__ == "__main__":
    print("SmartCell unified app: http://127.0.0.1:5000")
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
