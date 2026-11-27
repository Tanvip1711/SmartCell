# SmartCell Integration Notes

## Files added at project root
- `integration_app.py` — Flask application; serves Member 4 UI and connects upload requests to the classical CV module.
- `requirements-integration.txt` — minimal integration dependencies.
- `run_smartcell_integrated.bat` / `run_smartcell_integrated.ps1` — Windows launchers.
- `INTEGRATION_NOTES.md` — this note.

## Existing files adjusted
- `Member4/frontend/upload.html` — corrected duplicated remove control and made the form match the Flask API.
- `Member4/frontend/result.html` — added result summary, annotated image and candidate table.
- `Member4/frontend/script.js` — connects upload and result rendering to `/api/predict`.
- `Member4/frontend/style.css` — added responsive report styles while retaining the original design.
- `Member4/frontend/index.html` — added a link to Member 1's imaging report.
- `README.md` — added integration and run instructions.

No new files were added inside any member folder. Existing member source files and datasets were retained.

## Technical behavior
The backend uses `smartcell.classical.analyze_image`, which is the integrated/refactored Member 2 image-processing implementation. It saves the annotated image, segmentation mask, enhanced image and JSON summary under `results/integrated_runs/<run_id>/`.

## Member 3 AI integration (added)
Pipeline: `Frontend -> Flask (integration_app.py) -> OpenCV (smartcell.classical) -> AI (smartcell_ai.py) -> Result`.

- **New files:** `smartcell_ai.py` (adapter), `tests/test_integration.py`, `tests/test_evaluation.py`, `tests/evaluate_pipeline.py`.
- **Model weights placed where Member 3's code already expects them:** `models/malaria_cnn_finetuned_raw_best.keras`, `models/all_idb_leukemia_best.keras`, `results/yolo_malaria_run/weights/best.pt`.
- **Edited:** `integration_app.py` (`/api/predict` now runs the AI stage; `/api/health` reports AI readiness), `Member4/frontend/result.html|script.js|style.css` (AI result, confidence, cell counts, pipeline steps, AI-annotated image, disclaimer), small wording in `upload.html`, `requirements-integration.txt`.
- Member 3's own scripts are **not modified**: malaria runs `scripts/run_smartcell_pipeline.py` as a worker process (YOLOv8n finds the red blood cells, the fine-tuned CNN classifies each); ALL calls `scripts/leukemia_analyzer.py`.

### How each module behaves
| Module | Image size | What runs |
|---|---|---|
| Malaria | longer side <= 400 px (single cell) | CNN only (Member 3 `single_cell` mode) |
| Malaria | larger (blood smear field) | YOLOv8n -> crop each RBC -> CNN; reports flagged cells and estimated parasitemia |
| ALL | longer side <= 400 px (single cell) | EfficientNetB0 on the whole image (+ Member 3's PDF/JSON/TXT report) |
| ALL | larger (microscope field) | Member 2's OpenCV candidate boxes -> square crop per cell -> EfficientNetB0 per cell |

Confidence: single cell = model confidence in the predicted class. Malaria field = mean CNN confidence of the parasitized cells (or of the uninfected cells if none flagged). ALL field = highest blast probability among flagged cells (or mean normal probability if none flagged).
If a package or weight file is missing, or the AI worker fails, the API still returns the OpenCV result with `prediction: null` and the reason in `deep_learning_status`. No prediction is ever invented.

## Testing and evaluation
```
python -m unittest discover -s tests -v          # functional, computer-vision, adapter, integration, UI tests
python tests/evaluate_pipeline.py --task all --data dataset_all/test
python tests/evaluate_pipeline.py --task malaria --data <folder with Parasitized/ and Uninfected/>
```
Evaluation writes accuracy, precision, recall, specificity, F1, confusion matrix (PNG), processing time (OpenCV / AI / total) and the failed cases to `results/integration_evaluation/<task>_<time>/`. Tests marked "RealModelTests" are skipped automatically unless TensorFlow, PyTorch and Ultralytics are installed.
