# Week 4 Progress: YOLOv8n Blood-Cell Detection & Patient-Level Splitting

**Documented Period:** October 2026  
**Primary Scripts:** scripts/prepare_yolo_malaria.py, scripts/verify_yolo_labels.py, scripts/train_yolo_malaria.py, scripts/evaluate_yolo_malaria.py  

## Objectives Completed
1. **Annotation Conversion:** Parsed NIH Polygon Set annotations into normalized YOLO bounding box format ([class, x_center, y_center, width, height]).
2. **Patient-Level Stratification:** Split the 33 clinical patients (165 whole-smear images) to eliminate data leakage:
   - Train Partition: 23 patients, 115 images, 24,154 annotations
   - Validation Partition: 5 patients, 25 images, 5,310 annotations
   - Test Partition: 5 patients, 25 images, 4,800 annotations
3. **YOLOv8n Training:** Trained Ultralytics YOLOv8 nano on NVIDIA RTX 2050 GPU for 50 epochs (imgsz=640, atch=16).
4. **Evaluation:** Achieved **95.8% mAP50** on the untouched test partition, accurately detecting RBCs, WBCs, and rings.
