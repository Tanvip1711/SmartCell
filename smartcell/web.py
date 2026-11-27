"""Web-facing helper for the classical pipeline (used by scripts/smartcell_demo_app.py)."""
import base64

import cv2
import numpy as np

from .classical import analyze_image


def analyze_upload(file_bytes, filename="upload"):
    """Decode an uploaded image and run the classical pipeline.

    Returns a JSON-serialisable dict. Raises ValueError for undecodable images.
    """
    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image (unsupported or corrupted file).")

    res = analyze_image(img, filename)
    ok, png = cv2.imencode(".png", res.annotated)
    h, w = img.shape[:2]
    return {
        "success": True,
        "method": "classical_cv (resize -> Otsu -> contour/shape filters)",
        "image_name": filename,
        "original_size": {"width": w, "height": h},
        "polarity": res.polarity,
        "candidate_count": len(res.candidates),
        "candidates": [
            {**c.as_dict(), "box_original": list(b)}
            for c, b in zip(res.candidates, res.boxes_original())
        ],
        "annotated_png_base64": base64.b64encode(png.tobytes()).decode("ascii") if ok else None,
        "note": ("Unsupervised candidate detection only - no parasitized/uninfected "
                 "classification. Experimental research prototype; not for clinical use."),
    }
