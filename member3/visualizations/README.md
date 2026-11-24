# SmartCell — Member 3 Visualizations & Experimental Charts Directory

This directory provides a central index of all visual assets, evaluation graphs, microscope UI captures, and annotated detection overlays generated across the project.

All primary high-resolution visual artifacts are preserved in `results/` and organized into dedicated subdirectories.

## Visual Assets Directory Index

| Category | Description | Primary Folder / Files |
| :--- | :--- | :--- |
| **Microscope UI & Dashboard** | Full-resolution screenshots of the unified web interface, mode selector, live camera streaming, captured frame preview, and screening results. | [`results/visual_verification/`](../results/visual_verification/) |
| **ALL Leukemia Model Benchmark** | Training curves, multi-model ROC curves, test confusion matrices, dataset audit distributions, and sample lymphocyte/blast images. | [`results/all_idb/`](../results/all_idb/) |
| **YOLOv8 Blood-Cell Detections** | Ground-truth bounding box overlays, RBC/WBC class previews, and test-set detection predictions. | [`results/yolo_preview/`](../results/yolo_preview/) & [`results/yolo_malaria_run/`](../results/yolo_malaria_run/) |
| **Baseline Malaria CNN & MobileNetV2** | Accuracy/loss progression curves, confusion matrices, and false positive / false negative crop samples. | [`results/graphs/`](../results/graphs/) & [`results/confusion_matrix/`](../results/confusion_matrix/) |
| **Two-Stage Pipeline Outputs** | Annotated blood smears with red/green bounding boxes, per-cell thumbnail contact sheets, and clinical summary PDFs. | [`results/smartcell_pipeline/`](../results/smartcell_pipeline/) & [`results/demo_app_runs/`](../results/demo_app_runs/) |

## Key Verification Visuals

1. **Dashboard Mode Selection:** [`01_smartcell_header_and_mode_selection.png`](../results/visual_verification/01_smartcell_header_and_mode_selection.png)
2. **Live Microscope Video Stream:** [`02_mode2_microscope_camera_streaming.png`](../results/visual_verification/02_mode2_microscope_camera_streaming.png)
3. **Malaria Screening Results (Red/Green Boxes):** [`04_malaria_screening_results.png`](../results/visual_verification/04_malaria_screening_results.png)
4. **ALL Leukemia Classification Results:** [`05_all_leukemia_classification_results.png`](../results/visual_verification/05_all_leukemia_classification_results.png)
5. **ALL-IDB Multi-Model Comparison Chart:** [`model_comparison_chart.png`](../results/all_idb/model_comparison_chart.png)
6. **ALL-IDB ROC Curves:** [`roc_curves.png`](../results/all_idb/roc_curves.png)
7. **ALL-IDB Test Confusion Matrices:** [`confusion_matrices.png`](../results/all_idb/confusion_matrices.png)
