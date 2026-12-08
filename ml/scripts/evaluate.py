"""Run YOLO inference on phone photos and save annotated copies."""

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=PROJECT_ROOT / "models/current.pt")
    parser.add_argument("--images", type=Path, default=PROJECT_ROOT / "ml/data/own_photos/test/images")
    parser.add_argument("--conf", type=float, default=0.4, help="Minimum detection confidence")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "ml/runs/own_eval")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be between 0 and 1")
    if not args.images.is_dir():
        parser.error(f"Image folder does not exist: {args.images}. Add photos there or pass --images.")
    if not args.weights.is_file() or args.weights.stat().st_size == 0:
        parser.error(f"No trained weights at {args.weights}. Use set_current.py or pass --weights.")

    try:
        from ultralytics import YOLO
        from ultralytics.data.utils import IMG_FORMATS
    except ModuleNotFoundError as error:
        if error.name != "ultralytics":
            raise
        parser.error("Ultralytics is required for inference. Run python -m pip install ultralytics.")

    images = sorted(
        path for path in args.images.iterdir()
        if path.is_file() and path.suffix.lower().lstrip(".") in IMG_FORMATS
    )
    if not images:
        parser.error(f"No supported images found in {args.images}")
    if args.out.resolve() == args.images.resolve():
        parser.error("--out must differ from --images to keep the input photos separate.")

    args.out.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(args.weights))
    filename_width = max(len("Filename"), max(len(path.name) for path in images))
    print(f"{'Filename':<{filename_width}}  Detections (confidence)")
    print(f"{'-' * filename_width}  {'-' * len('Detections (confidence)')}")
    failed = 0
    for image in images:
        try:
            result, = model.predict(source=str(image), conf=args.conf, verbose=False)
            annotated = args.out / f"{image.name}.annotated.jpg"
            result.save(filename=str(annotated))
            detections = ", ".join(
                f"{result.names[int(class_id)]} ({confidence:.2f})"
                for class_id, confidence in zip(result.boxes.cls.tolist(), result.boxes.conf.tolist())
            )
        except (OSError, RuntimeError, ValueError) as error:
            failed += 1
            detections = "Inference or save failed"
            print(f"{image.name}: {error}", file=sys.stderr)
        print(f"{image.name:<{filename_width}}  {detections or 'None'}")

    print(f"Annotated images saved to {args.out.resolve()} ({len(images) - failed}/{len(images)}).")
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
