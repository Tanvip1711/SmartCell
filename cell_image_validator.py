
import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf


ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "cell_image_validator.keras"

CONFIG_PATH = (
    ROOT / "models" / "cell_image_validator_config.json"
)

_model = None
_config = None


class CellValidatorUnavailable(Exception):
    pass


def load_validator():

    global _model, _config

    if _model is not None and _config is not None:
        return _model, _config

    if not MODEL_PATH.exists():
        raise CellValidatorUnavailable(
            "Cell validation model is missing. "
            "Run train_cell_validator.py first."
        )

    if not CONFIG_PATH.exists():
        raise CellValidatorUnavailable(
            "Cell validation configuration is missing. "
            "Run train_cell_validator.py first."
        )

    try:

        _model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        _config = json.loads(
            CONFIG_PATH.read_text(encoding="utf-8")
        )

        return _model, _config

    except Exception as exc:

        _model = None
        _config = None

        raise CellValidatorUnavailable(
            f"Could not load cell validation model: {exc}"
        ) from exc


def validate_cell_image(image_bgr):

    """
    Classify an uploaded image as CELL or NON_CELL.

    Returns:
        {
            "accepted": bool,
            "label": str,
            "cell_probability": float,
            "threshold": float,
            "message": str
        }

    Images that do not reach the CELL confidence threshold are rejected.
    """

    if image_bgr is None:
        raise ValueError("No image was supplied.")

    if not isinstance(image_bgr, np.ndarray):
        raise ValueError("Invalid image data.")

    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Image must be a three-channel colour image.")

    height, width = image_bgr.shape[:2]

    if height < 64 or width < 64:
        raise ValueError(
            "Image is too small for blood-cell validation."
        )

    model, config = load_validator()

    image_size = int(config.get("image_size", 224))

    threshold = float(config.get("threshold", 0.90))

    # OpenCV uses BGR. The model was trained on RGB.
    image_rgb = cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB
    )

    image_rgb = cv2.resize(
        image_rgb,
        (image_size, image_size),
        interpolation=cv2.INTER_AREA
    )

    image_array = image_rgb.astype(np.float32)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    prediction = model.predict(
        image_array,
        verbose=0
    )

    cell_probability = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    accepted = cell_probability >= threshold

    if accepted:

        label = "CELL"

        message = (
            "The image passed the blood-cell microscopy image "
            "validation threshold."
        )

    else:

        label = "NON_CELL"

        message = (
            "Image rejected. It did not meet the required "
            "blood-cell microscopy confidence threshold. "
            "Please upload a genuine blood-cell microscopy image."
        )

    return {
        "accepted": bool(accepted),
        "label": label,
        "cell_probability": round(cell_probability, 6),
        "threshold": round(threshold, 6),
        "message": message
    }
