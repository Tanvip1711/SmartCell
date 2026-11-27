import cv2
import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

dataset_dirs = [
    BASE_DIR / "dataset" / "malaria",
    BASE_DIR / "dataset" / "all"
]

segmentation_base = BASE_DIR / "results" / "week2" / "segmentation"
output_base = BASE_DIR / "results" / "week2" / "evaluation"

MIN_AREA = 100
MAX_AREA = 20000
MIN_SIDE = 5
MAX_ASPECT_RATIO = 5.0
MIN_CIRCULARITY = 0.05

extensions = {".png", ".jpg", ".jpeg", ".bmp"}


def get_candidates(mask):
    contours, _ = cv2.findContours(
        mask.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    valid = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_AREA or area > MAX_AREA:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w < MIN_SIDE or h < MIN_SIDE:
            continue

        aspect_ratio = max(w, h) / max(min(w, h), 1)
        perimeter = cv2.arcLength(contour, True)

        circularity = (
            4 * 3.14159265 * area / (perimeter ** 2)
            if perimeter > 0 else 0
        )

        if aspect_ratio > MAX_ASPECT_RATIO:
            continue

        if circularity < MIN_CIRCULARITY:
            continue

        valid.append({
            "area": area,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "aspect_ratio": aspect_ratio,
            "circularity": circularity
        })

    return valid


for dataset_dir in dataset_dirs:

    if not dataset_dir.exists():
        print("Missing dataset:", dataset_dir)
        continue

    dataset_name = dataset_dir.name.lower()

    output_dir = output_base / dataset_name
    crops_dir = output_dir / "crops"

    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "evaluation_report.csv"

    image_paths = sorted([
        p for p in dataset_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    ])

    if not image_paths:
        print("No images found:", dataset_dir)
        continue

    with open(csv_path, "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_name",
            "polarity",
            "candidate_id",
            "area",
            "x",
            "y",
            "width",
            "height",
            "aspect_ratio",
            "circularity",
            "crop_path"
        ])

        for path in image_paths:

            image = cv2.imread(str(path))

            if image is None:
                print("Cannot read:", path.name)
                continue

            image = cv2.resize(image, (512, 512))

            mask_path = (
                segmentation_base
                / dataset_name
                / f"{path.stem}_otsu.png"
            )

            if mask_path.exists():
                mask = cv2.imread(
                    str(mask_path),
                    cv2.IMREAD_GRAYSCALE
                )

                if mask is None:
                    print("Cannot read mask:", mask_path)
                    continue

                mask = cv2.resize(mask, (512, 512))

            else:
                print("Otsu mask missing. Creating fallback:", path.name)

                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                blurred = cv2.GaussianBlur(gray, (5, 5), 0)

                _, mask = cv2.threshold(
                    blurred,
                    0,
                    255,
                    cv2.THRESH_BINARY + cv2.THRESH_OTSU
                )

            normal_candidates = get_candidates(mask)
            inverse_mask = cv2.bitwise_not(mask)
            inverse_candidates = get_candidates(inverse_mask)

            if len(inverse_candidates) > len(normal_candidates):
                selected_mask = inverse_mask
                candidates = inverse_candidates
                polarity = "inverted"
            else:
                selected_mask = mask
                candidates = normal_candidates
                polarity = "normal"

            annotated = image.copy()

            cv2.imwrite(
                str(output_dir / f"{path.stem}_mask.png"),
                selected_mask
            )

            for index, region in enumerate(candidates, start=1):

                x = region["x"]
                y = region["y"]
                w = region["w"]
                h = region["h"]

                crop = image[y:y + h, x:x + w]

                crop_name = f"{path.stem}_candidate_{index}.png"
                crop_path = crops_dir / crop_name

                cv2.imwrite(str(crop_path), crop)

                cv2.rectangle(
                    annotated,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated,
                    str(index),
                    (x, max(y - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1
                )

                writer.writerow([
                    path.name,
                    polarity,
                    index,
                    round(region["area"], 2),
                    x,
                    y,
                    w,
                    h,
                    round(region["aspect_ratio"], 3),
                    round(region["circularity"], 3),
                    str(crop_path.relative_to(BASE_DIR))
                ])

            annotated_path = output_dir / f"{path.stem}_filtered.png"
            cv2.imwrite(str(annotated_path), annotated)

            print(
                f"{dataset_name} | {path.name} | "
                f"Candidates: {len(candidates)} | "
                f"Polarity: {polarity}"
            )

    print("Report saved:", csv_path)
    print("Final candidate crops saved:", crops_dir)
    print("Evaluation completed for:", dataset_name)

print("\nDay 5 candidate evaluation completed.")