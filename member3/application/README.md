# SmartCell — Member 3 Web Application Architecture & Deployment Guide

This directory documents the full-stack architecture of the interactive SmartCell biomedical research platform.

## Architecture & Technology Stack

- **Backend Server:** Lightweight HTTP application server (`scripts/smartcell_demo_app.py`) built with standard Python HTTP server and multi-threading for zero-dependency execution.
- **Frontend Dashboard:** Modern responsive medical interface (`HTML5`, `CSS3`, `Vanilla JavaScript`) featuring clinical mode selectors, live WebRTC video canvas, per-cell thumbnail galleries, and interactive confidence gauges.
- **AI Inference Backends:**
  - *Malaria Mode:* Two-stage cascade linking Ultralytics YOLOv8n object detection (GPU/CPU) with TensorFlow 2.x domain-adapted CNN classification (CPU).
  - *ALL Leukemia Mode:* TensorFlow 2.x EfficientNetB0 transfer learning engine (`all_idb_leukemia_best.keras`).
- **Reporting Engine:** High-performance PDF generation powered by ReportLab (`scripts/pdf_report_generator.py` and `scripts/leukemia_pdf_generator.py`).

## Supported Clinical Modes

1. **Malaria Blood-Smear Multi-Cell Screening:**
   - Evaluates high-resolution thin blood-smear micrographs.
   - Detects all candidate RBCs and WBCs via YOLOv8n.
   - Filters WBCs and size outliers (<16 px).
   - Classifies each RBC crop as Parasitized or Uninfected.
   - Computes automated parasitemia percentage ($N_{\text{parasitized}} / N_{\text{total\_RBCs}} \times 100\%$).
   - Generates annotated blood smear with red (parasitized) and green (uninfected) bounding boxes.
2. **ALL Leukemia Single-Cell Classification:**
   - Evaluates high-resolution microscopic single white blood cell images.
   - Classifies cells into *Normal Lymphocyte (Healthy)* vs. *Lymphoblast (ALL Leukemia)*.
   - Displays prediction confidence percentage and risk tier.
   - Generates dedicated 2-page clinical PDF report.

## Launch Instructions

### Option 1: One-Click Windows Batch Launcher
Double click `launch_smartcell_demo.bat` in the repository root.

### Option 2: Command-Line Interface
```cmd
python scripts/smartcell_demo_app.py --host 127.0.0.1 --port 8501
```

Once started, open your web browser to `http://127.0.0.1:8501`.
