"""Single source of truth for project locations.

Everything is resolved relative to the repository root, or to the directory in
the SMARTCELL_ROOT environment variable (the same variable the demo app and the
Member 3 scripts already honour).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("SMARTCELL_ROOT", Path(__file__).resolve().parent.parent)).resolve()

SCRIPTS_DIR = ROOT / "scripts"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
SAMPLES_DIR = ROOT / "data" / "samples"
CLASSICAL_RESULTS_DIR = RESULTS_DIR / "classical"

DEMO_APP = SCRIPTS_DIR / "smartcell_demo_app.py"
MALARIA_PIPELINE = SCRIPTS_DIR / "run_smartcell_pipeline.py"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
