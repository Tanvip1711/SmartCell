# SmartCell — Member 3 Verification & Automated Test Suites

This directory documents the automated test suites, regression test protocols, and execution logs engineered by Member 3 to validate system accuracy, numerical stability, edge cases, and hardware interfaces.

## Automated Test Suites Overview

| Test Script | Objective | Key Assertions / Verifications | Primary Output Log |
| :--- | :--- | :--- | :--- |
| [`scripts/test_all_idb_and_regression.py`](../scripts/test_all_idb_and_regression.py) | ALL Leukemia verification & Malaria regression | Evaluates test lymphocyte and blast images; asserts >90% confidence on known ground truth; generates leukemia PDF; verifies malaria pipeline produces identical 74 parasitized RBC counts without regression. | [`results/all_idb/phase9_testing_and_regression_report.json`](../results/all_idb/phase9_testing_and_regression_report.json) |
| [`scripts/test_leukemia_microscope_capture.py`](../scripts/test_leukemia_microscope_capture.py) | Microscope acquisition & ALL inference | Simulates browser canvas snapshot; tests black/blank frame rejection gates; executes end-to-end classification; validates PDF report generation. | [`results/metrics/leukemia_microscope_capture_verification_report.json`](../results/metrics/leukemia_microscope_capture_verification_report.json) |
| [`scripts/verify_live_browser_ui.py`](../scripts/verify_live_browser_ui.py) | Web application endpoint & DOM testing | Probes web server on port 8501; verifies HTTP 200 responses; validates Mode 1 and Mode 2 switching; verifies sample gallery loading. | Console & Screenshot artifacts |
| [`scripts/verify_microscope_capture.py`](../scripts/verify_microscope_capture.py) | Hardware & WebRTC camera test | Probes UVC video stream; tests frame capture; verifies Laplacian blur variance detection ($\sigma^2 < 100$); tests black-frame rejection. | [`results/metrics/microscope_capture_verification_report.json`](../results/metrics/microscope_capture_verification_report.json) |
| [`scripts/verify_pdf_report.py`](../scripts/verify_pdf_report.py) | PDF layout & content schema test | Validates ReportLab generation; checks exact page counts; asserts Section A through H presence; verifies research disclaimer formatting. | [`results/metrics/pdf_report_no_section_f_verification_report.json`](../results/metrics/pdf_report_no_section_f_verification_report.json) |
| [`scripts/verify_phase7_demo.py`](../scripts/verify_phase7_demo.py) | Interactive demo verification | Tests 3 model choices $\times$ 2 crop strategies (6 combinations); verifies zero-detection fallback; tests corrupted image handling. | [`results/metrics/phase7_demo_verification_report.json`](../results/metrics/phase7_demo_verification_report.json) |
| [`scripts/verify_phase8_final.py`](../scripts/verify_phase8_final.py) | End-to-end reproducibility check | Re-evaluates untouched test smear `IMG_20150819_133447.jpg`; validates exact reproducibility of cell counts, parasitemia (37.95%), and CSV/JSON schemas. | [`results/metrics/phase8_final_verification_report.json`](../results/metrics/phase8_final_verification_report.json) |

## How to Execute the Regression & Verification Suite

From the repository root (`member3/` or `D:\smartcell`):

```cmd
python scripts/test_all_idb_and_regression.py
python scripts/test_leukemia_microscope_capture.py
python scripts/verify_microscope_capture.py
python scripts/verify_pdf_report.py
```
