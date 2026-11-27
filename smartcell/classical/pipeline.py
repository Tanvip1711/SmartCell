"""End-to-end classical pipeline: preprocess -> segment -> detect candidates -> export."""
import csv
from dataclasses import dataclass, field
from pathlib import Path

import cv2

from ..paths import IMAGE_EXTENSIONS
from .preprocessing import preprocess, WORK_SIZE
from .segmentation import segment
from .detection import select_candidates, Candidate


@dataclass
class AnalysisResult:
    image_name: str
    polarity: str
    candidates: list
    scale_x: float            # original_width  / WORK_SIZE
    scale_y: float            # original_height / WORK_SIZE
    images: dict = field(default_factory=dict)   # intermediate images (BGR / gray)
    annotated: object = None

    def boxes_original(self):
        """Candidate boxes (x, y, w, h) mapped back to the ORIGINAL image resolution.

        This is the hook for combining with the deep-learning pipeline, whose
        detections are in original-image pixels.
        """
        return [
            (round(c.x * self.scale_x), round(c.y * self.scale_y),
             round(c.w * self.scale_x), round(c.h * self.scale_y))
            for c in self.candidates
        ]


def analyze_image(image_bgr, name="image", size=WORK_SIZE):
    """Run the whole classical pipeline on an in-memory BGR image (no disk I/O)."""
    h0, w0 = image_bgr.shape[:2]
    pre = preprocess(image_bgr, size)
    seg = segment(pre["blurred"])
    mask, cands, polarity = select_candidates(seg["otsu"])

    annotated = pre["resized"].copy()
    for i, c in enumerate(cands, 1):
        cv2.rectangle(annotated, (c.x, c.y), (c.x + c.w, c.y + c.h), (0, 255, 0), 2)
        cv2.putText(annotated, str(i), (c.x, max(c.y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    return AnalysisResult(
        image_name=name, polarity=polarity, candidates=cands,
        scale_x=w0 / size, scale_y=h0 / size,
        images={**pre, **seg, "selected_mask": mask}, annotated=annotated,
    )


def list_images(folder):
    return sorted(p for p in Path(folder).iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def run_folder(input_dir, output_dir, save_intermediates=True, log=print):
    """Process every image in `input_dir`; write masks, crops, annotated images and a CSV report.

    Output layout (same columns as Member 2's evaluation_report.csv):
        <output_dir>/evaluation_report.csv
        <output_dir>/<stem>_filtered.png, <stem>_mask.png
        <output_dir>/crops/<stem>_candidate_<n>.png
        <output_dir>/intermediates/<stem>_{gray,blurred,enhanced,otsu,adaptive,opening,morphology}.png
    """
    input_dir, output_dir = Path(input_dir), Path(output_dir)
    crops_dir = output_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    inter_dir = output_dir / "intermediates"
    if save_intermediates:
        inter_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(input_dir)
    if not images:
        log(f"No images found in {input_dir}")
        return []

    rows, results = [], []
    for path in images:
        img = cv2.imread(str(path))
        if img is None:
            log(f"Cannot read: {path.name}")
            continue
        res = analyze_image(img, path.name)
        results.append(res)
        stem = path.stem

        resized = res.images["resized"]
        cv2.imwrite(str(output_dir / f"{stem}_filtered.png"), res.annotated)
        cv2.imwrite(str(output_dir / f"{stem}_mask.png"), res.images["selected_mask"])
        if save_intermediates:
            for key in ("gray", "blurred", "enhanced", "otsu", "adaptive", "opening", "morphology"):
                cv2.imwrite(str(inter_dir / f"{stem}_{key}.png"), res.images[key])

        for i, c in enumerate(res.candidates, 1):
            crop_path = crops_dir / f"{stem}_candidate_{i}.png"
            cv2.imwrite(str(crop_path), resized[c.y:c.y + c.h, c.x:c.x + c.w])
            rows.append([path.name, res.polarity, i, round(c.area, 2), c.x, c.y, c.w, c.h,
                         round(c.aspect_ratio, 3), round(c.circularity, 3),
                         crop_path.relative_to(output_dir).as_posix()])
        log(f"{input_dir.name} | {path.name} | candidates: {len(res.candidates)} | polarity: {res.polarity}")

    with open(output_dir / "evaluation_report.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_name", "polarity", "candidate_id", "area", "x", "y", "width", "height",
                    "aspect_ratio", "circularity", "crop_path"])
        w.writerows(rows)
    log(f"Report saved: {output_dir / 'evaluation_report.csv'}")
    return results
