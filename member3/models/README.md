# SmartCell — Member 3: Model Checkpoints & Setup Guide

To keep the GitHub repository lightweight and avoid committing large binary weights (`~98.8 MB` total across `.keras` and `.pt` checkpoints), the trained model checkpoints are stored locally in `D:\smartcell` and excluded from Git version control.

## Preserved Model Checkpoints Inventory

| Model Role | Local Path in `D:\smartcell` | Filename | Size (Bytes) | Framework / Format |
| :--- | :--- | :--- | :---: | :--- |
| **Stage 1 YOLOv8n Detector (Best)** | `D:\smartcell\results\yolo_malaria_run\weights\best.pt` | `best.pt` | `6,227,690` (~5.94 MB) | Ultralytics PyTorch (`YOLOv8n`) |
| **Stage 1 YOLOv8n Detector (Last)** | `D:\smartcell\results\yolo_malaria_run\weights\last.pt` | `last.pt` | `6,227,690` (~5.94 MB) | Ultralytics PyTorch (`YOLOv8n`) |
| **Base YOLOv8n Pretrained Weights** | `D:\smartcell\yolov8n.pt` | `yolov8n.pt` | `6,549,796` (~6.25 MB) | Ultralytics PyTorch (`YOLOv8n`) |
| **Stage 2 Baseline CNN (Phase 1)** | `D:\smartcell\models\malaria_cnn_best.keras` | `malaria_cnn_best.keras` | `22,257,316` (~21.23 MB) | TensorFlow / Keras 3 (`.keras`) |
| **Stage 2 MobileNetV2 (Phase 2)** | `D:\smartcell\models\malaria_mobilenetv2_best.keras` | `malaria_mobilenetv2_best.keras` | `19,307,715` (~18.41 MB) | TensorFlow / Keras 3 (`.keras`) |
| **Stage 2 Domain-Adapted Raw CNN (Phase 6 — Recommended)** | `D:\smartcell\models\malaria_cnn_finetuned_raw_best.keras` | `malaria_cnn_finetuned_raw_best.keras` | `22,256,757` (~21.23 MB) | TensorFlow / Keras 3 (`.keras`) |
| **Stage 2 Domain-Adapted Masked CNN (Phase 6)** | `D:\smartcell\models\malaria_cnn_finetuned_masked_best.keras` | `malaria_cnn_finetuned_masked_best.keras` | `22,256,757` (~21.23 MB) | TensorFlow / Keras 3 (`.keras`) |
| **Class Index Mapping (Included in Git)** | `D:\smartcell\models\malaria_class_names.json` | `malaria_class_names.json` | `46` | JSON (`{"0": "Uninfected", "1": "Parasitized"}`) |

## How to Reproduce or Place Checkpoints Locally

1. **Place Existing Checkpoints**:
   - Copy the `.keras` files into `D:\smartcell\models\`.
   - Copy `best.pt` into `D:\smartcell\results\yolo_malaria_run\weights\best.pt`.
2. **Or Regenerate via Training Scripts**:
   - **Phase 1 Baseline CNN**: `D:\smartcell\venv\Scripts\python.exe scripts/train_cnn.py`
   - **Phase 2 MobileNetV2**: `D:\smartcell\venv\Scripts\python.exe scripts/train_mobilenetv2.py`
   - **Phase 4 YOLOv8n Detector**: `D:\smartcell\venv_yolo\Scripts\python.exe scripts/train_yolo_malaria.py`
   - **Phase 6 Domain-Adapted CNNs (`finetuned_raw` & `finetuned_masked`)**:
     ```powershell
     D:\smartcell\venv\Scripts\python.exe scripts/prepare_domain_crops.py
     D:\smartcell\venv\Scripts\python.exe scripts/train_eval_domain_adaptation.py
     ```


---

# Acute Lymphoblastic Leukemia (ALL) Model Checkpoints Inventory

In addition to the Malaria models above, SmartCell includes dedicated deep learning models trained on the authoritative ALL-IDB2 (Acute Lymphoblastic Leukemia Image Database) benchmark for single white blood cell classification (Normal Lymphocyte vs. Lymphoblast).

## Preserved ALL Model Checkpoints Inventory

| Model Architecture | Local Path in D:\smartcell | Filename | Size (Bytes) | Test Accuracy | Precision | Sensitivity | Specificity | F1-Score | ROC-AUC | Inference Latency | Framework / Format |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Custom CNN Baseline** | D:\smartcell\models\all_idb_custom_cnn_best.keras | ll_idb_custom_cnn_best.keras | 1,308,889 (~1.25 MB) | 48.72% | 0.00% | 0.00% | 100.00% | 0.0000 | 0.8684 | 114.3 ms | TensorFlow / Keras 3 (.keras) |
| **MobileNetV2 Transfer Learning** | D:\smartcell\models\all_idb_mobilenetv2_best.keras | ll_idb_mobilenetv2_best.keras | 20,340,099 (~19.40 MB) | 94.87% | 90.91% | 100.00% | 89.47% | 0.9524 | 1.0000 | 161.5 ms | TensorFlow / Keras 3 (.keras) |
| **EfficientNetB0 Transfer Learning (BEST)** | D:\smartcell\models\all_idb_efficientnetb0_best.keras | ll_idb_efficientnetb0_best.keras | 28,919,786 (~27.58 MB) | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **1.0000** | 213.2 ms | TensorFlow / Keras 3 (.keras) |
| **Production Production Model Alias** | D:\smartcell\models\all_idb_leukemia_best.keras | ll_idb_leukemia_best.keras | 28,919,786 (~27.58 MB) | **100.00%** | **100.00%** | **100.00%** | **100.00%** | **1.0000** | **1.0000** | 213.2 ms | TensorFlow / Keras 3 (.keras) |
| **ALL Model Metadata (Included in Git)** | D:\smartcell\models\all_idb_model_metadata.json | ll_idb_model_metadata.json | 1,292 | — | — | — | — | — | — | — | JSON Configuration |

## How to Reproduce or Place ALL Checkpoints Locally

1. **Place Checkpoints**:
   - Copy ll_idb_leukemia_best.keras (or ll_idb_efficientnetb0_best.keras) into D:\smartcell\models\.
   - Ensure ll_idb_model_metadata.json is located in D:\smartcell\models\.
2. **Regenerate via Benchmark Scripts**:
   - **Audit Datasets**: python scripts/audit_all_idb_datasets.py
   - **Prepare & Split Dataset**: python scripts/prepare_all_idb_dataset.py
   - **Train Benchmark Models**: python scripts/train_all_idb_models.py
   - **Evaluate & Select Production Model**: python scripts/evaluate_and_select_all_idb_model.py
