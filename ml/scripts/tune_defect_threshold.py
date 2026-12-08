"""Measure image-level defect false alarms and detection rates."""

import argparse
from pathlib import Path

if __package__:
    from .combined_inference import DEFECT_CLASSES, DEFECT_WEIGHTS, ROOT, load_model, select_device
else:
    from combined_inference import DEFECT_CLASSES, DEFECT_WEIGHTS, ROOT, load_model, select_device


THRESHOLDS = (0.25, 0.35, 0.45, 0.55, 0.65)
REPORT = ROOT / "ml/runs/_defect_threshold.md"


def test_images(folder, class_name, *, include):
    from ultralytics.data.utils import IMG_FORMATS, check_det_dataset

    config = check_det_dataset(folder / "data.yaml", autodownload=False, split="test")
    class_id = next((index for index, name in config["names"].items() if name == class_name), None)
    if class_id is None:
        raise ValueError(f"{class_name!r} is missing from {folder / 'data.yaml'}")

    images = Path(config["test"])
    labels = images.with_name("labels")
    selected = []
    for image in sorted(images.rglob("*")):
        if image.suffix.lower().lstrip(".") not in IMG_FORMATS or not image.is_file():
            continue
        label = (labels / image.relative_to(images)).with_suffix(".txt")
        class_ids = {int(line.split()[0]) for line in label.read_text(encoding="utf-8-sig").splitlines() if line.strip()}
        if (class_id in class_ids) == include:
            selected.append(image)
    if not selected:
        raise ValueError(f"No matching test images in {images}")
    return selected


def score_images(model, paths, device, imgsz):
    totals = [0] * len(THRESHOLDS)
    batch_size = 8
    for start in range(0, len(paths), batch_size):
        batch = paths[start:start + batch_size]
        results = model.predict(
            [str(path) for path in batch], conf=THRESHOLDS[0], imgsz=imgsz,
            device=device, verbose=False,
        )
        if len(results) != len(batch):
            raise RuntimeError("The defect model returned fewer predictions than input images.")
        for result in results:
            boxes = result.boxes
            confidence = float(boxes.conf.max().item()) if boxes is not None and len(boxes) else 0.0
            for index, threshold in enumerate(THRESHOLDS):
                totals[index] += confidence > threshold
    return totals


def tune(args):
    healthy = test_images(ROOT / "ml/data/merged", "chili_defect", include=False)
    defects = test_images(ROOT / "ml/data/merged_defect", "defect", include=True)
    device = select_device(args.device)
    model = load_model(args.defect, DEFECT_CLASSES)
    print(f"Device: {device}. Scoring {len(healthy):,} healthy-proxy and {len(defects):,} known-defect images.", flush=True)
    # Running at the lowest cutoff retains the confidence scores needed for every higher cutoff.
    false_alarms = score_images(model, healthy, device, args.imgsz)
    detected = score_images(model, defects, device, args.imgsz)

    lines = [
        "# Defect threshold sweep", "",
        f"Healthy proxy: {len(healthy):,} main test images without a `chili_defect` annotation.",
        f"Known defects: {len(defects):,} defect-only test images with a `defect` annotation.",
        "An image is positive when it has at least one defect prediction above the confidence cutoff.", "",
        "| Confidence | Healthy false alarms | False alarm rate | Known defects detected | Detection rate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for threshold, false, true in zip(THRESHOLDS, false_alarms, detected):
        lines.append(f"| {threshold:.2f} | {false:,}/{len(healthy):,} | {false / len(healthy):.2%} | "
                     f"{true:,}/{len(defects):,} | {true / len(defects):.2%} |")
    recommendation = next((threshold for threshold, count in zip(THRESHOLDS, false_alarms)
                           if 10 * count < len(healthy)), None)
    if recommendation is None:
        lines += ["", "**Recommendation:** No tested cutoff had a false alarm rate under 10%."]
    else:
        lines += ["", f"**Recommendation:** Use `--conf-defect {recommendation:.2f}`, the lowest tested cutoff "
                  "with a false alarm rate under 10%."]
    report = "\n".join(lines) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Report: {args.out.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defect", type=Path, default=DEFECT_WEIGHTS)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out", type=Path, default=REPORT)
    args = parser.parse_args(argv)
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    try:
        tune(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Threshold sweep failed: {error}\n")


if __name__ == "__main__":
    main()
