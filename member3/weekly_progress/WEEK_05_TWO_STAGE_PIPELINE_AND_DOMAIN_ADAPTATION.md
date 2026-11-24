# Week 5 Progress: Two-Stage Pipeline & Domain Adaptation

**Documented Period:** October 2026  
**Primary Scripts:** scripts/run_smartcell_pipeline.py, scripts/prepare_domain_crops.py, scripts/train_eval_domain_adaptation.py, scripts/evaluate_two_stage_test_set.py  

## Objectives Completed
1. **Domain Gap Discovery:** Identified that feeding detector bounding box crops directly to models trained on cropped single-cell archives caused a domain shift due to background debris and partial neighboring cells.
2. **Domain-Adapted Crop Generation:** Generated patient-partitioned crops from whole smears:
   - Raw crops: extracted bounding box with minimal padding.
   - Elliptical-masked crops: background suppressed using fitted ellipses.
3. **CNN Fine-Tuning:** Fine-tuned baseline CNN on the domain-specific crops. The **Fine-Tuned Raw CNN** achieved **96.1% accuracy** and **95.7% sensitivity** on held-out test crops.
4. **End-to-End Evaluation:** Evaluated all 25 held-out test blood smears, penalizing detector misses. Achieved automated parasitemia estimation closely matching pathologist ground truth.
