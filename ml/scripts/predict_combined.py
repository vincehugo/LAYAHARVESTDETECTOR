"""Combine harvest-stage and defect predictions on images or video."""

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
from time import perf_counter

if __package__:
    from .combined_outlines import normalized_geometry
    from .combined_inference import (
        CONF_DEFECT, CONF_MAIN, CROPS, DAMAGED_CONF, DEFECT_WEIGHTS, LINK_THRESHOLD, MAIN_WEIGHTS, ROOT,
        CombinedDetector, harvest_summary,
    )
else:
    from combined_outlines import normalized_geometry
    from combined_inference import (
        CONF_DEFECT, CONF_MAIN, CROPS, DAMAGED_CONF, DEFECT_WEIGHTS, LINK_THRESHOLD, MAIN_WEIGHTS, ROOT,
        CombinedDetector, harvest_summary,
    )


OUTPUT = ROOT / "ml/runs/predict_combined"
FIELDS = (
    "file", "frame", "crop", "stage", "defective", "main_conf", "defect_conf", "x1", "y1", "x2", "y2",
    "defect_source", "possible_damage", "defect_count", "status",
)
HEALTHY, DEFECTIVE, CAUTION = (50, 185, 45), (35, 40, 235), (0, 155, 255)


def annotate(cv2, frame, detection, outline, labels):
    height, width = frame.shape[:2]
    def pixel(x, y):
        return min(width - 1, round(x * width)), min(height - 1, round(y * height))

    x1, y1, x2, y2 = detection["box"]
    left, top = pixel(x1, y1)
    if detection["crop"] is None or detection["status"] == "check":
        color = CAUTION
    else:
        color = DEFECTIVE if detection["status"] == "damaged" else HEALTHY
    if outline == "none":
        cv2.rectangle(frame, (left, top), pixel(x2, y2), color, 3)
    elif polygon := detection["polygon"]:
        vertices = [pixel(*point) for point in polygon]
        for start, end in zip(vertices, vertices[1:] + vertices[:1]):
            cv2.line(frame, start, end, color, 3, cv2.LINE_AA)
    else:
        ellipse = detection["ellipse"]
        cv2.ellipse(frame, pixel(ellipse["cx"], ellipse["cy"]),
                    (round(ellipse["rx"] * width), round(ellipse["ry"] * height)),
                    ellipse["angle"], 0, 360, color, 3, cv2.LINE_AA)
    if detection["crop"] is None:
        label = f"defect (unlinked) {detection['defect_conf']:.2f}"
    else:
        confidence = detection["main_conf"]
        label = f"{detection['crop']} {detection['stage']} {confidence:.2f}"
        if detection["status"] in {"check", "damaged"}:
            label += " - damaged" if detection["status"] == "damaged" else " - possible damage"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    if text_width + 8 > width and detection["status"] in {"check", "damaged"}:
        label = "damaged" if detection["status"] == "damaged" else "possible damage"
        (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, 1)
    label_width = min(width, text_width + 8)
    label_height = text_height + baseline + 8
    x = max(0, min(left, width - label_width))
    y = max(0, min(top - label_height if top >= label_height else top, height - label_height))
    candidates = [y]
    for offset in range(label_height + 2, height, label_height + 2):
        candidates.extend((y + offset, y - offset))
    y = next((row for row in candidates if 0 <= row <= height - label_height and all(
        x + label_width <= ox or ox + ow <= x or row + label_height <= oy or oy + oh <= row
        for ox, oy, ow, oh in labels
    )), y)
    labels.append((x, y, label_width, label_height))
    cv2.rectangle(frame, (x, y), (x + label_width, y + label_height), color, -1)
    cv2.putText(frame, label, (x + 4, y + text_height + 4), font, scale, (0, 0, 0), 1, cv2.LINE_AA)


def process_frame(cv2, frame, source, frame_number, writer, counts, detector, outline, *, strict=True,
                  damaged_conf=DAMAGED_CONF):
    prediction = detector.predict(frame, outline, strict=strict, damaged_conf=damaged_conf)
    detections = prediction.detections
    height, width = frame.shape[:2]
    unlinked = fallbacks = fruit_count = 0
    labels = []
    for detection in [*detections, *(
        {"crop": None, "stage": None, "main_conf": None, "defective": False, "possible_damage": False,
         "defect_count": 0, "defect_source": defect["defect_source"], "defect_conf": defect["confidence"],
         "status": "", **normalized_geometry(defect["box"], 1, 1)}
        for defect in prediction.unlinked_defects
    )]:
        crop, stage, defective = (detection[key] for key in ("crop", "stage", "defective"))
        possible_damage = detection["possible_damage"]
        main_conf, defect_conf = (detection[key] for key in ("main_conf", "defect_conf"))
        pixels = (f"{n * size:.2f}" for n, size in zip(detection["box"], (width, height, width, height)))
        writer.writerow([source, frame_number, crop, stage, defective,
                         f"{main_conf:.6f}" if main_conf is not None else "",
                         f"{defect_conf:.6f}" if defect_conf is not None else "", *pixels,
                         detection["defect_source"], possible_damage, detection["defect_count"], detection["status"]])
        if crop is None:
            unlinked += 1
        else:
            fruit_count += 1
            fallbacks += outline == "sam" and detection["shape_type"] == "ellipse"
        annotate(cv2, frame, detection, outline, labels)
    for crop, totals in harvest_summary(detections).items():
        counts[crop].update(totals)
    return unlinked, fallbacks, fruit_count


def available_path(output):
    candidate = output
    number = 2
    while candidate.exists() or candidate.is_symlink():
        candidate = output.with_stem(f"{output.stem}_{number}")
        number += 1
    return candidate


def open_sources(value):
    from ultralytics.data.utils import IMG_FORMATS, VID_FORMATS

    path = Path(value)
    if not path.exists() and value.isdecimal():
        return [(int(value), Path(f"webcam_{value}"), True)]
    if path.is_dir():
        paths = sorted(file for file in path.rglob("*") if file.is_file())
        root = path
    elif path.is_file():
        paths, root = [path], path.parent
    else:
        raise FileNotFoundError(f"Source does not exist: {value}")
    sources = []
    for file in paths:
        extension = file.suffix.lower().lstrip(".")
        if extension in IMG_FORMATS or extension in VID_FORMATS:
            sources.append((str(file), file.relative_to(root), extension in VID_FORMATS))
    if not sources:
        raise ValueError(f"No supported images or videos in {value}")
    return sources


def write_video(cv2, source, target, process):
    capture = cv2.VideoCapture(source)
    output = None
    frames = 0
    unlinked = 0
    try:
        if not capture.isOpened():
            raise OSError(f"Could not open video source: {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30.0
        if isinstance(source, int):
            print("Recording webcam predictions. Press Ctrl+C to finish.")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if output is None:
                size = (frame.shape[1], frame.shape[0])
                output = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                if not output.isOpened():
                    raise OSError(f"Could not write MP4 video: {target}")
            unlinked += process(frame, frames)
            output.write(frame)
            frames += 1
    except KeyboardInterrupt:
        if not isinstance(source, int):
            raise
    finally:
        capture.release()
        if output is not None:
            output.release()
    if not frames:
        raise OSError(f"No readable frames in video source: {source}")
    return frames, unlinked


def predict(args):
    import cv2
    from ultralytics.utils.patches import imread, imwrite

    sources = open_sources(args.source)
    detector = CombinedDetector(args.main, args.defect, device=args.device, imgsz=args.imgsz,
                                conf_main=args.conf_main, conf_defect=args.conf_defect,
                                link_threshold=args.link_threshold, use_sam=args.outline == "sam", defect_mode=args.defect_mode)
    out = available_path(args.out).resolve()
    out.mkdir(parents=True)
    counts = {crop: Counter() for crop in CROPS}
    frames = unlinked = fallbacks = fruit_count = 0
    elapsed = 0.0
    print(f"Inference device: {detector.device}")

    with (out / "results.csv").open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(FIELDS)
        for source, relative, video in sources:
            target = available_path(out / "annotated" / relative.with_suffix(".mp4" if video else ".jpg"))
            target.parent.mkdir(parents=True, exist_ok=True)

            def process(frame, number):
                nonlocal fallbacks, fruit_count, elapsed
                started = perf_counter()
                missed, fallback_count, total = process_frame(
                    cv2, frame, relative.as_posix(), number, writer, counts, detector, args.outline,
                    strict=args.strict, damaged_conf=args.damaged_conf,
                )
                elapsed += perf_counter() - started
                fallbacks += fallback_count
                fruit_count += total
                return missed

            if video:
                frame_count, missed = write_video(cv2, source, target, process)
            else:
                frame = imread(source)
                if frame is None:
                    raise OSError(f"Could not read image: {source}")
                missed = process(frame, 0)
                if not imwrite(str(target), frame):
                    raise OSError(f"Could not write image: {target}")
                frame_count = 1
            frames += frame_count
            unlinked += missed

    print(f"Processed {frames:,} images/frames.")
    print("Crop | Unripe | Half | Ripe | Damaged | Check | Not ready | Ready to harvest")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---: | ---:")
    for name, crop in counts.items():
        print(f"{name} | {crop['unripe']} | {crop['half']} | {crop['ripe']} | {crop['damaged']} | "
              f"{crop['check']} | {crop['not_ready']} | {crop['ready']}")
    print(f"Unlinked defects: {unlinked}")
    print(f"Average inference and rendering: {elapsed / frames * 1000:.1f} ms/image")
    if args.outline == "sam":
        print(f"SAM ellipse fallbacks: {fallbacks}/{fruit_count} fruit detections")
    print(f"Output folder: {out}")
    return out


def ratio(value):
    value = float(value)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("expected a value from 0 to 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="Image, folder, video file, or webcam index")
    parser.add_argument("--main", type=Path, default=MAIN_WEIGHTS)
    parser.add_argument("--defect", type=Path, default=DEFECT_WEIGHTS)
    parser.add_argument("--conf-main", type=ratio, default=CONF_MAIN)
    parser.add_argument("--conf-defect", type=ratio, default=CONF_DEFECT)
    parser.add_argument("--defect-mode", choices=("main_only", "both"), default="both",
                        help="Use the main model alone or also run the defect model for possible damage")
    parser.add_argument("--damaged-conf", type=ratio, default=DAMAGED_CONF)
    parser.add_argument("--strict", action=argparse.BooleanOptionalAction, default=True,
                        help="Use --no-strict to let only main-model defects change readiness")
    parser.add_argument("--link-threshold", "--link_threshold", "--link", type=ratio, default=LINK_THRESHOLD,
                        help="Minimum fraction of a defect box that must overlap its fruit (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="0")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--outline", choices=("none", "ellipse", "sam"), default="ellipse",
                        help="Draw boxes (none), ellipses, or MobileSAM polygons with ellipse fallback")
    args = parser.parse_args(argv)
    if args.imgsz <= 0:
        parser.error("--imgsz must be positive")
    try:
        predict(args)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
