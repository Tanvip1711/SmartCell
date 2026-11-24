# Week 1–2 Progress: Dataset Audit, Stratified Splitting & Baseline Single-Cell CNN

**Documented Period:** Early October 2026  
**Primary Scripts:** scripts/check_dataset.py, scripts/check_duplicates.py, scripts/split_dataset.py, scripts/train_cnn.py, scripts/evaluate_cnn.py  

## Objectives Completed
1. **Dataset Integrity Audit:** Executed automated inspection across all 27,558 single-cell images in the NIH malaria dataset (13,779 Parasitized, 13,779 Uninfected). Confirmed zero corrupt images and validated RGB formats.
2. **Duplicate Detection:** Scanned file MD5 hashes to identify and catalog identical duplicate files across classes.
3. **Stratified Splitting:** Created a deterministic 70/15/15 train/val/test split using 
andom_state=42:
   - Training Set: 19,290 images (9,645 Parasitized, 9,645 Uninfected)
   - Validation Set: 4,132 images (2,066 Parasitized, 2,066 Uninfected)
   - Untouched Test Set: 4,136 images (2,068 Parasitized, 2,068 Uninfected)
4. **Baseline CNN Development:** Implemented custom 4-block Conv2D network with Batch Normalization, ReLU activations, Dropout (0.5), and sigmoid output.
5. **Evaluation Results:** Achieved **95.77% test accuracy**, **95.21% sensitivity**, **96.32% specificity**, and **0.9576 F1-score** on untouched test images.
