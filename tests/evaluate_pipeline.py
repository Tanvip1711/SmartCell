"""Evaluate the integrated SmartCell pipeline (Flask -> OpenCV -> AI) on a labelled image folder.

Produces the research-discussion metrics: accuracy, precision, recall (sensitivity), specificity, F1,
confusion matrix, processing time (OpenCV / AI / total) and the list of failed cases.

Every image goes through the SAME code path as the web app (POST /api/predict), so the numbers describe
the integrated system, not just the bare model.

Usage (from the project root, in the environment where TensorFlow/PyTorch are installed):

    # ALL: folder with 0_normal/ and 1_blast/ sub-folders (Member 3's dataset_all/test layout)
    python tests/evaluate_pipeline.py --task all --data dataset_all/test

    # Malaria single cells: folder with Uninfected/ and Parasitized/ sub-folders
    python tests/evaluate_pipeline.py --task malaria --data cell_images_test

    # Any folder layout via a CSV with columns: filename,label   (label = 0/1 or the class name)
    python tests/evaluate_pipeline.py --task all --data some_dir --labels labels.csv

Options: --limit N (first N images per class), --out DIR (default results/integration_evaluation/<task>_<time>)

Outputs in --out: metrics.json, predictions.csv, failed_cases.csv, confusion_matrix.png, report.md

Definitions
  positive class  = Parasitized (malaria) / Lymphoblast (ALL)
  failed case     = (a) wrong prediction (false positive / false negative), or
                    (b) no usable prediction (AI unavailable, error, "inconclusive") - counted separately
                    and excluded from the confusion matrix, but reported.
"""
import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
TASKS = {
    "malaria": {"module": "malaria", "pos": "parasitized", "neg": "uninfected",
                "pos_names": ("parasitized", "1", "pos", "positive"), "neg_names": ("uninfected", "0", "neg", "negative"),
                "pos_pred": "parasitized", "neg_pred": "uninfected", "labels": ("Uninfected", "Parasitized")},
    "all": {"module": "all", "pos": "1_blast", "neg": "0_normal",
            "pos_names": ("1_blast", "blast", "lymphoblast", "1", "pos", "positive"),
            "neg_names": ("0_normal", "normal", "healthy", "0", "neg", "negative"),
            "pos_pred": "lymphoblast", "neg_pred": "normal", "labels": ("Normal", "Lymphoblast")},
}


def collect(task, data_dir, labels_csv, limit):
    cfg, items = TASKS[task], []
    data_dir = Path(data_dir)
    if labels_csv:
        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                lab = row["label"].strip().lower()
                y = 1 if lab in cfg["pos_names"] else 0 if lab in cfg["neg_names"] else None
                if y is None:
                    raise SystemExit(f"Unknown label '{row['label']}' in {labels_csv}")
                items.append((data_dir / row["filename"], y))
        return items
    for y, names in ((0, cfg["neg_names"]), (1, cfg["pos_names"])):
        subdirs = {d.name.lower(): d for d in data_dir.iterdir() if d.is_dir()}      # case-insensitive match
        folder = next((subdirs[n] for n in names if n in subdirs), None)
        if folder is None:
            raise SystemExit(f"Could not find a class folder for {'positive' if y else 'negative'} under {data_dir} "
                             f"(looked for {names}). Use --labels for other layouts.")
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
        items += [(p, y) for p in (files[:limit] if limit else files)]
    return items


def metrics_from_counts(tp, fp, tn, fn):
    div = lambda a, b: a / b if b else 0.0            # noqa: E731
    precision, recall = div(tp, tp + fp), div(tp, tp + fn)
    return {"accuracy": div(tp + tn, tp + fp + tn + fn), "precision": precision, "recall_sensitivity": recall,
            "specificity": div(tn, tn + fp), "f1": div(2 * precision * recall, precision + recall),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def summarise_times(values):
    if not values:
        return {"mean": None, "median": None, "p95": None, "max": None}
    v = sorted(values)
    return {"mean": round(statistics.fmean(v), 4), "median": round(statistics.median(v), 4),
            "p95": round(v[min(len(v) - 1, int(0.95 * len(v)))], 4), "max": round(v[-1], 4)}


def predict_one(client, module, path):
    """One end-to-end call through the Flask API. Returns (prediction_or_None, confidence, timing, error)."""
    import io
    t0 = time.perf_counter()
    r = client.post("/api/predict", content_type="multipart/form-data",
                    data={"screeningType": module, "bloodImage": (io.BytesIO(path.read_bytes()), path.name)})
    wall = time.perf_counter() - t0
    if r.status_code != 200:
        return None, None, {"total_seconds": wall}, (r.get_json() or {}).get("error", f"HTTP {r.status_code}")
    d = r.get_json()
    timing = dict(d.get("processing_time") or {})
    timing["wall_seconds"] = wall
    return d.get("prediction"), d.get("confidence"), timing, d.get("ai_error")


def evaluate(task, items, client=None, log=print):
    cfg = TASKS[task]
    if client is None:
        import integration_app
        client = integration_app.app.test_client()
    rows = []
    for i, (path, y_true) in enumerate(items, 1):
        pred, conf, timing, err = predict_one(client, cfg["module"], path)
        if pred == cfg["pos_pred"]:
            y_pred = 1
        elif pred == cfg["neg_pred"]:
            y_pred = 0
        else:
            y_pred = None
        outcome = ("failed_no_prediction" if y_pred is None else
                   "correct" if y_pred == y_true else "false_positive" if y_pred == 1 else "false_negative")
        rows.append({"filename": path.name, "path": str(path), "true_label": y_true, "prediction": pred,
                     "pred_label": y_pred, "confidence": conf, "outcome": outcome,
                     "error": err or "", "opencv_seconds": timing.get("opencv_seconds"),
                     "ai_seconds": timing.get("ai_seconds"), "total_seconds": timing.get("total_seconds", timing.get("wall_seconds"))})
        if i % 25 == 0 or i == len(items):
            log(f"  {i}/{len(items)} images processed")
    return rows


def build_report(task, rows):
    scored = [r for r in rows if r["pred_label"] is not None]
    tp = sum(1 for r in scored if r["true_label"] == 1 and r["pred_label"] == 1)
    fp = sum(1 for r in scored if r["true_label"] == 0 and r["pred_label"] == 1)
    tn = sum(1 for r in scored if r["true_label"] == 0 and r["pred_label"] == 0)
    fn = sum(1 for r in scored if r["true_label"] == 1 and r["pred_label"] == 0)
    m = metrics_from_counts(tp, fp, tn, fn)
    col = lambda k: [r[k] for r in rows if r[k] is not None]      # noqa: E731
    return {
        "task": task, "images_total": len(rows), "images_scored": len(scored),
        "images_without_prediction": len(rows) - len(scored),
        "metrics": m,
        "confusion_matrix": {"labels": list(TASKS[task]["labels"]), "matrix": [[tn, fp], [fn, tp]],
                             "note": "rows = true class, columns = predicted class"},
        "processing_time_seconds": {"opencv": summarise_times(col("opencv_seconds")),
                                    "ai": summarise_times(col("ai_seconds")),
                                    "total": summarise_times(col("total_seconds"))},
        "failed_cases": {"false_positive": fp, "false_negative": fn,
                         "no_prediction": len(rows) - len(scored)},
    }


def save_confusion_png(report, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    cm = report["confusion_matrix"]["matrix"]
    labels = report["confusion_matrix"]["labels"]
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix ({report['task']})")
    top = max(max(r) for r in cm) or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i][j], ha="center", va="center", color="white" if cm[i][j] > top / 2 else "black", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def write_outputs(report, rows, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    cols = ["filename", "true_label", "prediction", "confidence", "outcome", "error", "opencv_seconds", "ai_seconds",
            "total_seconds", "path"]
    for name, subset in (("predictions.csv", rows), ("failed_cases.csv", [r for r in rows if r["outcome"] != "correct"])):
        with open(out / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(subset)
    png = save_confusion_png(report, out / "confusion_matrix.png")

    m, t, cm = report["metrics"], report["processing_time_seconds"], report["confusion_matrix"]
    lines = [f"# SmartCell integrated pipeline evaluation - {report['task']}", "",
             f"Images: {report['images_total']} (scored {report['images_scored']}, "
             f"no usable prediction {report['images_without_prediction']})", "",
             "| Metric | Value |", "|---|---|"]
    for k, label in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall_sensitivity", "Recall (sensitivity)"),
                     ("specificity", "Specificity"), ("f1", "F1-score")):
        lines.append(f"| {label} | {m[k]:.4f} |")
    lines += ["", "Confusion matrix (rows = true, columns = predicted)", "",
              f"| | Pred {cm['labels'][0]} | Pred {cm['labels'][1]} |", "|---|---|---|",
              f"| True {cm['labels'][0]} | {cm['matrix'][0][0]} | {cm['matrix'][0][1]} |",
              f"| True {cm['labels'][1]} | {cm['matrix'][1][0]} | {cm['matrix'][1][1]} |", "",
              "Processing time per image (seconds)", "", "| Stage | mean | median | p95 | max |", "|---|---|---|---|---|"]
    for stage in ("opencv", "ai", "total"):
        s = t[stage]
        lines.append(f"| {stage} | {s['mean']} | {s['median']} | {s['p95']} | {s['max']} |")
    fc = report["failed_cases"]
    lines += ["", f"Failed cases: {fc['false_positive']} false positive, {fc['false_negative']} false negative, "
                  f"{fc['no_prediction']} without prediction - see failed_cases.csv.", ""]
    if png:
        lines.append("![confusion matrix](confusion_matrix.png)")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", choices=TASKS, required=True)
    ap.add_argument("--data", required=True, help="folder of class sub-folders (or the base folder for --labels)")
    ap.add_argument("--labels", help="optional CSV with columns filename,label")
    ap.add_argument("--limit", type=int, default=0, help="max images per class (0 = all)")
    ap.add_argument("--out", help="output folder")
    args = ap.parse_args(argv)

    items = collect(args.task, args.data, args.labels, args.limit)
    if not items:
        raise SystemExit("No images found.")
    print(f"Evaluating {len(items)} images through Flask -> OpenCV -> AI ({args.task})")
    rows = evaluate(args.task, items)
    report = build_report(args.task, rows)
    out = write_outputs(report, rows, args.out or ROOT / "results" / "integration_evaluation" /
                        f"{args.task}_{time.strftime('%Y%m%d_%H%M%S')}")
    m = report["metrics"]
    print(f"accuracy={m['accuracy']:.4f} precision={m['precision']:.4f} recall={m['recall_sensitivity']:.4f} "
          f"f1={m['f1']:.4f}  (no prediction: {report['images_without_prediction']})")
    print(f"Saved to {out}")
    return report


if __name__ == "__main__":
    main()
