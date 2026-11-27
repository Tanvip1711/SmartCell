# SmartCell — AI-Assisted Blood Cell Screening

One repository for the whole project: the imaging study (Member 1), the classical image-processing
pipeline (Member 2) and the deep-learning screening platform with its web app (Member 3).

> **Research prototype. Not a medical device and not for clinical use.**

## What's inside

| Part | Owner | What it does | Where |
|---|---|---|---|
| Imaging-conditions study | Member 1 | Documents magnification, illumination, focus, resolution and camera setup for the sample images | `docs/member1/` |
| Classical CV pipeline | Member 2 | Preprocess (CLAHE) → Otsu / adaptive threshold + morphology → contour candidates with shape filters | `smartcell/classical/` |
| Malaria screening | Member 3 | Two-stage YOLOv8n detector + domain-adapted CNN → per-cell labels and parasitemia % | `scripts/run_smartcell_pipeline.py` |
| Leukemia (ALL) screening | Member 3 | EfficientNetB0 single-cell classifier (Normal lymphocyte vs. lymphoblast) | `scripts/leukemia_analyzer.py` |
| Web demo app + PDF reports | Member 3 | Dual-mode dashboard, live microscope capture, ReportLab PDFs | `scripts/smartcell_demo_app.py` |

How they connect: the classical pipeline is importable (`smartcell.classical.analyze_image`) and is
exposed in the web app as `POST /api/classical`. Its boxes can be mapped back to original-image pixels
(`AnalysisResult.boxes_original()`), the same coordinate space as the YOLO detections, so the two
detectors can be compared or combined.

## Quick start

```bash
pip install -r requirements-classical.txt      # enough for the classical pipeline + web endpoint
python -m smartcell check                      # shows which dependencies / model files are present
python -m smartcell classical                  # run on data/samples/{malaria,all} -> results/classical/latest/
python -m unittest discover -s tests -v        # regression tests (classical output == Member 2's original)
```

Full stack (CNN, leukemia model, PDF reports):

```bash
pip install -r requirements.txt                # TensorFlow environment
pip install -r requirements-yolo.txt           # use a separate venv for this one (PyTorch / Ultralytics)
python -m smartcell app                        # http://127.0.0.1:8501   (or ./launch_smartcell_demo.sh, launch_smartcell_demo.bat)
python -m smartcell malaria --help             # arguments are forwarded to scripts/run_smartcell_pipeline.py
```

The app works with whatever is installed; mode availability is shown in its status panel.
**Model weights are not in git** — see `models/README.md` for the inventory and how to regenerate them.

### Classical endpoint

```bash
curl -F "image_file=@data/samples/malaria/img_002.png" http://127.0.0.1:8501/api/classical
```
Returns candidate boxes (resized and original coordinates), shape metrics, and an annotated PNG (base64).
This is unsupervised candidate detection only — it does **not** classify parasitized vs. uninfected.

## Repository layout

```
smartcell/            unified Python package + CLI  (python -m smartcell ...)
  classical/            Member 2 pipeline as importable functions
  web.py                glue used by the demo app's /api/classical
scripts/              Member 3: training, evaluation, pipeline, demo app, verification
models/               class-name / metadata JSON (weights are git-ignored)
dataset/              dataset configs, statistics, YOLO label files (raw images are git-ignored)
data/samples/         Member 2's sample images (malaria/, all/)
results/              Member 3's metrics + demo runs;  classical/  holds Member 2's Week 1-2 outputs
docs/                 member1/, member2/, member3/ (README, project log, demo guide, weekly progress)
tests/                regression tests
archive/              superseded code kept for reference (see below)
```

All paths resolve from the repo root, or from `SMARTCELL_ROOT` if set. Nothing depends on `D:\smartcell`.

## Where things moved

| Before | Now |
|---|---|
| `member2/src/*.py` (5 scripts, `plt.show()`, fixed dataset list) | `smartcell/classical/` (functions + CLI); originals in `archive/member2_src_legacy/` |
| `member2/dataset/`, `member2/results/` | `data/samples/`, `results/classical/` |
| `member3/scripts/`, `models/`, `results/`, `dataset/` | same names at the repo root |
| `member3/README.md`, `docs/`, `weekly_progress/` | `docs/member3/` |
| `Member1/image analysis report.pdf` | `docs/member1/image_analysis_report.pdf` |
| `member3/src/` (older copies of the app/pipeline) | `archive/member3_src_legacy/` — `scripts/` has the current versions |

## Known gaps

- `docs/member3/*` still describe the original `D:\smartcell` setup in prose; behaviour is unchanged, only the paths in code were made portable.
- Trained weights and raw datasets must be provided locally; the TensorFlow / YOLO paths could not be exercised from the archive alone.
- Stage 1 (YOLO) and Stage 2 (TensorFlow) run in separate workers by design; if you only have one environment the pipeline falls back to the current interpreter.
- The classical detector is a baseline: it reports candidates, not diagnoses.


---

## Unified application (Member 4 frontend + Members 1–3 integration)

The project now includes a root-level Flask integration entry point. The original member folders and research scripts are retained.

### Contributions included
- **Member 1:** the image-analysis report remains under `Member1/` and is accessible from the web interface using **Research Report**.
- **Member 2:** the classical image pipeline is called from the web upload endpoint: resizing, grayscale conversion, Gaussian blur, CLAHE enhancement, Otsu segmentation, contour extraction and candidate shape filtering. The original `member2/src/` scripts are retained.
- **Member 3:** the trained models are now connected to the web upload: malaria (YOLOv8n + fine-tuned CNN) and ALL (EfficientNetB0) run after the OpenCV stage through `smartcell_ai.py`, which calls Member 3's unchanged scripts. See `INTEGRATION_NOTES.md`.
- **Member 4:** the existing HTML/CSS/JavaScript frontend is served by Flask. Its upload page now calls the integrated API and the result page displays the annotated image and candidate measurements.

### Run on Windows
1. Install Python 3.11 or 3.12.
2. Double-click `run_smartcell_integrated.bat`.
3. Open `http://127.0.0.1:5000` if the browser does not open automatically.

Or run manually:

```powershell
python -m pip install -r requirements-integration.txt
python integration_app.py
```

The application accepts JPG, PNG, WEBP, BMP and TIFF images up to 10 MB. Results are stored in `results/integrated_runs/`.

### Model weights and environment
The trained weights are in `models/` (`malaria_cnn_finetuned_raw_best.keras`, `all_idb_leukemia_best.keras`) and `results/yolo_malaria_run/weights/best.pt`. They are git-ignored, so copy them with the project. `pip install -r requirements-integration.txt` installs TensorFlow, PyTorch (via Ultralytics) and the other dependencies. `/api/health` shows what is ready. If a model cannot run, the upload still returns the OpenCV result and says why; it never fabricates a prediction.

**Research-use limitation:** AI screening output and candidate detection are not a diagnosis of malaria or ALL. This application is an academic research prototype and must not be used for clinical decisions.
