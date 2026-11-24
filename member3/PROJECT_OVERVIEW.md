# SmartCell — Member 3 Comprehensive Project Overview

**Developer & Researcher:** Member 3  
**Project:** SmartCell — AI-Assisted Blood Cell Screening Research Platform  
**Target Repository:** https://github.com/Tanvip1711/SmartCell/tree/main/member3  
**Date of Update:** November 2026  

---

## 1. Executive Summary & Objective

SmartCell is an AI-assisted biomedical imaging platform engineered to address the critical shortage of expert hematologists and pathologists in resource-limited settings. Microscopic examination of peripheral blood smears remains the clinical gold standard for hematologic diagnostics, yet manual differential counting is labor-intensive, error-prone, and fatigue-sensitive.

Member 3 owns the end-to-end engineering, machine learning pipelines, hardware-software integration, and evaluation methodologies for two core clinical screening modules:
1. **Malaria Blood-Smear Multi-Cell Screening:** A two-stage cascade combining YOLOv8n object detection (localizing thousands of candidate red blood cells across whole-smear microscope fields) with a domain-adapted fine-tuned Convolutional Neural Network (classifying each cell crop as *Parasitized* vs. *Uninfected* and computing automated parasitemia percentage).
2. **Acute Lymphoblastic Leukemia (ALL) Single-Cell Classification:** A deep learning transfer-learning subsystem trained on the authoritative ALL-IDB2 benchmark, discriminating malignant lymphoblasts from benign normal lymphocytes with state-of-the-art generalization.
3. **Microscope & Camera Hardware Integration:** A browser-native WebRTC/UVC camera pipeline enabling direct image acquisition from USB digital microscopes, complete with automated optical quality validation (blur detection, blank/black-frame rejection).
4. **Unified Interactive Research Platform:** A streamlined web application with dual disease modes, automated multi-page clinical PDF generation (via ReportLab), tabular and structured JSON exports, and zero-modification local reproduction.

---

## 2. Member 3 Technical Contributions Matrix

| Domain | Deliverable | Technical Description | Primary Artifacts |
| :--- | :--- | :--- | :--- |
| **Malaria Detection** | Stage 1 YOLOv8n Detector | Ultralytics YOLOv8 nano trained on NIH thin blood-smear polygons; patient-level stratified split (50/25/25); RBC, WBC, and schizont localization. | scripts/train_yolo_malaria.py, scripts/evaluate_yolo_malaria.py, 
esults/yolo_malaria_run/ |
| **Malaria Classification** | Stage 2 Domain-Adapted CNN | Custom 4-block Conv2D network fine-tuned on real whole-smear RBC crops; eliminates domain shift between isolated cell crops and detector bounding boxes. | scripts/prepare_domain_crops.py, scripts/train_eval_domain_adaptation.py, models/malaria_cnn_finetuned_raw_best.keras |
| **Two-Stage Pipeline** | End-to-End Orchestrator | Fully decoupled pipeline linking detector coordinates with classification confidence, parasitemia quantification, box-size filtering, and WBC exclusion. | scripts/run_smartcell_pipeline.py, 
esults/smartcell_pipeline/ |
| **Leukemia Classification** | ALL-IDB Benchmark & Models | Rigorous dataset audit of ALL-IDB1/2; comparative benchmark of Custom CNN, MobileNetV2, and EfficientNetB0; production model selection. | scripts/audit_all_idb_datasets.py, scripts/train_all_idb_models.py, scripts/evaluate_and_select_all_idb_model.py |
| **Leukemia Inference** | Dedicated Inference Engine | Single-cell inference engine with test-time augmentation, prediction confidence, diagnostic risk stratification, and limitation reporting. | scripts/leukemia_analyzer.py, models/all_idb_leukemia_best.keras |
| **Hardware Integration** | USB Microscope Acquisition | WebRTC getUserMedia() video streaming, dynamic UVC device enumeration, frame freeze, canvas capture, black-frame & blur rejection. | scripts/smartcell_demo_app.py, scripts/verify_microscope_capture.py, 
esults/visual_verification/ |
| **Reporting & Exports** | PDF Report Generation | Standalone ReportLab generator producing publication-grade clinical summaries with specimen telemetry, figure annotations, and disclaimers. | scripts/pdf_report_generator.py, scripts/leukemia_pdf_generator.py |
| **Web Interface** | Unified Medical Dashboard | Responsive UI supporting Mode 1 (Malaria Full-Smear & Single-Cell) and Mode 2 (ALL Leukemia Single-Cell), live microscope tab, and sample gallery. | scripts/smartcell_demo_app.py, launch_smartcell_demo.bat |
| **Verification & QA** | Automated Test Suites | End-to-end test scripts for regression testing, zero-detection edge case handling, invalid image handling, and headless browser UI validation. | scripts/test_all_idb_and_regression.py, scripts/test_leukemia_microscope_capture.py, scripts/verify_live_browser_ui.py |

---

## 3. Two-Stage Malaria Screening Architecture

`
[Microscope Smear / Digital Input]
                │
                ▼
┌─────────────────────────────────┐
│ Stage 1: YOLOv8n RBC Detector   │
│ - mAP50: 95.8% (Test Set)       │
│ - Patient-Stratified Inference  │
└────────────────┬────────────────┘
                │ Bounding Box Coordinates [x1, y1, x2, y2]
                ▼
┌─────────────────────────────────┐
│ Crop Extraction & Filter Gate   │
│ - Exclude WBCs (ID 2)           │
│ - Reject min-size (<16px)       │
│ - Aspect ratio boundary clamp   │
└────────────────┬────────────────┘
                │ Candidate RBC Crops (Normalized 100x100)
                ▼
┌─────────────────────────────────┐
│ Stage 2: Fine-Tuned Raw CNN     │
│ - Test Accuracy: 96.1%          │
│ - Test Sensitivity: 95.7%       │
└────────────────┬────────────────┘
                │ Per-Cell Class Label & Probabilities
                ▼
┌──────────────────────────────────────────────────────────┐
│ Clinical Synthesis & Parasitemia Quantification         │
│ - Parasitized Count / Total Valid RBC Count              │
│ - Annotated Blood Smear Generation (Red/Green Boxes)     │
│ - Automated PDF Clinical Report + CSV / JSON Data Dumps  │
└──────────────────────────────────────────────────────────┘
`

---

## 4. ALL Leukemia Classification System

### 4.1 Benchmark Evaluation on ALL-IDB2 Holdout Test Set (39 Images)

| Model Architecture | Test Accuracy | Precision | Sensitivity (Recall) | Specificity | F1-Score | ROC-AUC | Inference Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN Baseline** | 48.72% | 0.00% | 0.00% | 100.00% | 0.0000 | 0.8684 | 114.3 ms |
| **MobileNetV2 Transfer Learning** | 94.87% | 90.91% | 100.00% | 89.47% | 0.9524 | 1.0000 | 161.5 ms |
| **EfficientNetB0 (Production Selected)** | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **1.0000** | **213.2 ms** |

### 4.2 Key Discoveries & Engineering Decisions
- **Zero Data Leakage:** Evaluated exclusively on untouched ALL-IDB2 patient-isolated samples with verified pathologist ground-truth labels.
- **Why EfficientNetB0 Won:** Achieved perfect discrimination (19/19 Normal Lymphocytes, 20/20 Lymphoblasts) without false negatives, coupled with low generalization gap (2.96% train-val gap).
- **Clinical Prudence:** Dedicated medical disclaimer included on every report emphasizing that computational classification serves strictly as an assistive second-opinion tool and does not replace bone marrow biopsy or flow cytometry.

---

## 5. Microscope Integration & Camera Quality Assurance

- **WebRTC Native Camera Access:** Direct integration via browser 
avigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1920 }, height: { ideal: 1080 } } }).
- **Hardware Agnostic:** Compatible with any standard UVC USB digital microscope (e.g., Tobo, Celestron, Jiusion, Plugable) and integrated webcams.
- **Pre-Inference Quality Validation:**
  - **Black-Frame Guard:** Flags frames with mean luminance $< 15$ to reject lens cap occlusion.
  - **Blank-Frame Guard:** Flags oversaturated white frames (mean luminance $> 245$).
  - **Blur / Defocus Warning:** Computes Laplacian variance ($\sigma^2 < 100$) alerting the operator to adjust microscope fine-focus before running inference.

---

## 6. How to Run Locally

### 1. Requirements
- Python 3.10+ (or Python 3.11/3.12)
- Dependencies installed via: pip install -r requirements.txt

### 2. Launch Interactive Web Application
`cmd
launch_smartcell_demo.bat
`
Or via CLI:
`cmd
python scripts/smartcell_demo_app.py --host 127.0.0.1 --port 8501
`

### 3. Run Automated Regression Test Suite
`cmd
python scripts/test_all_idb_and_regression.py
python scripts/test_leukemia_microscope_capture.py
`

---

## 7. Research Ethics & Clinical Disclaimer
SmartCell is an academic research prototype developed strictly for educational and scientific demonstration. It is not certified as a medical device (CE-IVD or FDA clearance) and must not be utilized for autonomous clinical decision-making or patient treatment management without direct validation by a certified medical laboratory professional.
