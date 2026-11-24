# Week 3 Progress: Transfer Learning with MobileNetV2 & Model Benchmarking

**Documented Period:** October 2026  
**Primary Scripts:** scripts/train_mobilenetv2.py, scripts/evaluate_mobilenetv2.py, scripts/compare_models.py, scripts/error_analysis.py  

## Objectives Completed
1. **Transfer Learning Pipeline:** Adapted lightweight MobileNetV2 architecture pretrained on ImageNet for single-cell malaria classification.
2. **Training & Regularization:** Trained with frozen base features followed by unfreezing top layers with lower learning rate ( 	imes 10^{-4}$).
3. **Comparative Analysis:** Benchmarked Baseline CNN vs. MobileNetV2 on the identical 4,136 test partition:
   - Baseline CNN: 95.77% accuracy, 95.21% sensitivity, 96.32% specificity, 114.3 ms inference latency.
   - MobileNetV2: 96.06% accuracy, 95.89% sensitivity, 96.23% specificity, 161.5 ms inference latency.
4. **Error Analysis:** Exported false positive and false negative cell images (
esults/predictions/) to examine morphological borderline cases, staining artifacts, and platelet overlaps.
