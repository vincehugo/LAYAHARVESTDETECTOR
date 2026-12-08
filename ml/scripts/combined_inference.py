"""Shared model loading, inference and harvest counts for the API and CLI."""

from dataclasses import dataclass, field
import logging
from pathlib import Path
from threading import Lock
from typing import Literal

import numpy as np
from torch.cuda import OutOfMemoryError

if __package__:
    from .combined_outlines import load_sam, normalized_box, normalized_geometry, refine_fruits
else:
    from combined_outlines import load_sam, normalized_box, normalized_geometry, refine_fruits


ROOT = Path(__file__).resolve().parents[2]
MAIN_WEIGHTS = ROOT / "models/main_best.pt"
DEFECT_WEIGHTS = ROOT / "models/defect_best.pt"
OUTPUT = ROOT / "ml/runs/predict_combined"
CROPS = ("tomato", "chili", "bellpepper")
STAGES = ("unripe", "half", "ripe")
FRUIT_CLASSES = {f"{crop}_{stage}": (crop, stage) for crop in CROPS for stage in STAGES}
MAIN_CLASSES = set(FRUIT_CLASSES) | {"chili_defect"}
DEFECT_CLASSES = {"defect"}
CONF_MAIN = 0.40
CONF_DEFECT = 0.35
DAMAGED_CONF = 0.60
LINK_THRESHOLD = 0.50
DefectMode = Literal["main_only", "both"]
Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class Fruit:
    box: Box
    crop: str
    stage: str
    confidence: float


@dataclass(frozen=True)
class Defect:
    box: Box
    confidence: float
    source: Literal["main_model", "defect_model"]


@dataclass
class CombinedPrediction:
    detections: list[dict]
    suppressed: list[dict]
    unlinked_defects: list[dict] = field(default_factory=list)


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def intersection_area(first: Box, second: Box) -> float:
    x1, y1, x2, y2 = first
    other_x1, other_y1, other_x2, other_y2 = second
    width = max(0, min(x2, other_x2) - max(x1, other_x1))
    height = max(0, min(y2, other_y2) - max(y1, other_y1))
    return width * height


def suppress_fruit_duplicates(fruits):
    """Keep the strongest overlapping fruit regardless of its crop or stage."""
    kept = []
    suppressed = []
    for fruit in sorted(fruits, key=lambda item: item.confidence, reverse=True):
        area = box_area(fruit.box)
        for winner, winner_area in kept:
            shared = intersection_area(fruit.box, winner.box)
            if shared and (shared >= 0.60 * (area + winner_area - shared) or shared >= 0.85 * min(area, winner_area)):
                suppressed.append(fruit)
                break
        else:
            kept.append((fruit, area))
    return [fruit for fruit, _ in kept], suppressed


def link_defects(fruits, defects, threshold=LINK_THRESHOLD):
    """Assign each defect to the fruit covering the most of its box."""
    links = [[] for _ in fruits]
    unlinked = []
    fruit_areas = [box_area(fruit.box) for fruit in fruits]
    for defect in defects:
        defect_area = box_area(defect.box)
        dx1, dy1, dx2, dy2 = defect.box
        center_x, center_y = (dx1 + dx2) / 2, (dy1 + dy2) / 2
        best_index = None
        best_score = (0.0, 0.0)
        if defect_area > 0:
            for index, (fruit, fruit_area) in enumerate(zip(fruits, fruit_areas)):
                x1, y1, x2, y2 = fruit.box
                if defect_area > 1.5 * fruit_area or not (x1 <= center_x <= x2 and y1 <= center_y <= y2):
                    continue
                coverage = intersection_area(fruit.box, defect.box) / defect_area
                score = (coverage, -fruit_area)
                if coverage >= threshold and score > best_score:
                    best_index, best_score = index, score
        if best_index is None:
            unlinked.append(defect)
        else:
            links[best_index].append(defect)
    return links, unlinked


def at_least(confidence, threshold):
    return confidence >= threshold or confidence == float(np.float32(threshold))


def damage_fields(matches, stage, width, height, *, damaged_conf, strict, threshold_main_damage=False):
    defective = any(match.source == "main_model" for match in matches)
    source = "main_model" if defective else "defect_model" if matches else "none"
    confidence = max((match.confidence for match in matches), default=None)
    status = "ready" if stage == "ripe" else "not_ready"
    main_override = defective and not threshold_main_damage
    if main_override or (strict and confidence is not None and at_least(confidence, damaged_conf)):
        status = "damaged"
    elif strict and matches:
        status = "check"
    return {
        "status": status,
        "damage_conf": confidence,
        "defective": defective,
        "possible_damage": source == "defect_model",
        "defect_source": source,
        "defect_count": len(matches),
        "defect_conf": confidence,
        "linked_defects": [defect_row(match, width, height, damaged_conf, threshold_main_damage) for match in matches],
    }


def defect_row(defect, width, height, damaged_conf, threshold_main_damage=False):
    damaged = (defect.source == "main_model" and not threshold_main_damage) or at_least(defect.confidence, damaged_conf)
    return {
        "defect_source": defect.source, "confidence": defect.confidence,
        "status": "damaged" if damaged else "check", "box": normalized_box(defect.box, width, height),
    }


def select_device(requested):
    from ultralytics.utils.checks import cuda_is_available

    if requested.lower() == "cpu":
        return "cpu"
    if not requested.isdecimal():
        raise ValueError("--device must be a CUDA index or 'cpu'")
    return int(requested) if cuda_is_available() else "cpu"


def load_model(path, expected):
    from ultralytics import YOLO

    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    model = YOLO(str(path))
    names = set(model.names.values())
    if names != expected:
        raise ValueError(f"Unexpected classes in {path}: {', '.join(sorted(names))}")
    return model


def detections(result):
    boxes = result.boxes
    if boxes is None:
        return
    coords = boxes.xyxy.cpu().tolist()
    classes = boxes.cls.cpu().tolist()
    confidences = boxes.conf.cpu().tolist()
    for box, class_id, confidence in zip(coords, classes, confidences):
        yield result.names[int(class_id)], tuple(box), confidence


class CombinedDetector:
    def __init__(
        self, main=MAIN_WEIGHTS, defect=DEFECT_WEIGHTS, *, device="0", imgsz=640,
        conf_main=CONF_MAIN, conf_defect=CONF_DEFECT, link_threshold=LINK_THRESHOLD, use_sam=False, defect_mode="both",
    ):
        self.device = select_device(device)
        self.options = {"device": self.device, "imgsz": imgsz, "verbose": False}
        self.conf_main, self.conf_defect, self.link_threshold = conf_main, conf_defect, link_threshold
        self.main = load_model(main, MAIN_CLASSES)
        self.defect = load_model(defect, DEFECT_CLASSES) if defect_mode == "both" else None
        self.sam = load_sam() if use_sam else None
        self._lock = Lock()

    def predict(self, frame, outline="ellipse", *, conf_main=None, conf_defect=None,
                defect_mode: DefectMode = "both", link_threshold=None,
                damaged_conf=DAMAGED_CONF, strict=True, check_conf=None) -> CombinedPrediction:
        conf_main = self.conf_main if conf_main is None else conf_main
        conf_defect = self.conf_defect if conf_defect is None else conf_defect
        if check_conf is not None:
            conf_defect = check_conf
        threshold = self.link_threshold if link_threshold is None else link_threshold
        with self._lock:
            main_cutoff = conf_main if check_conf is None else float(np.nextafter(np.float32(min(conf_main, check_conf)), np.float32(-1)))
            main, = self.main.predict(frame, conf=main_cutoff, **self.options)
            defects = []
            if self.defect is not None and defect_mode == "both":
                # Ultralytics uses a strict greater-than comparison on float32 scores.
                model_cutoff = max(0.0, float(np.nextafter(np.float32(conf_defect), np.float32(-1))))
                damage, = self.defect.predict(frame, conf=model_cutoff, **self.options)
                defects.extend(Defect(box, confidence, "defect_model") for _, box, confidence in detections(damage)
                               if at_least(confidence, conf_defect))
            fruits = []
            for label, box, confidence in detections(main):
                if label == "chili_defect":
                    if check_conf is None or at_least(confidence, check_conf):
                        defects.append(Defect(box, confidence, "main_model"))
                elif at_least(confidence, conf_main):
                    crop, stage = FRUIT_CLASSES[label]
                    fruits.append(Fruit(box, crop, stage, confidence))

            fruits, suppressed = suppress_fruit_duplicates(fruits)
            boxes = [fruit.box for fruit in fruits]
            if outline == "sam":
                try:
                    polygons = refine_fruits(frame, boxes, self.sam, self.device)
                except OutOfMemoryError:
                    raise
                except (RuntimeError, ValueError, OSError) as error:
                    logging.getLogger(__name__).warning("MobileSAM inference failed (%s). Using ellipses.", error)
                    self.sam = None
                    polygons = [None] * len(boxes)
            else:
                polygons = [None] * len(boxes)

            links, unlinked = link_defects(fruits, defects, threshold)
            height, width = frame.shape[:2]
            rows = []
            for fruit, matches, polygon in zip(fruits, links, polygons):
                rows.append({
                    "id": len(rows) + 1,
                    "crop": fruit.crop, "stage": fruit.stage, "main_conf": fruit.confidence,
                    **damage_fields(matches, fruit.stage, width, height, damaged_conf=damaged_conf, strict=strict,
                                    threshold_main_damage=check_conf is not None and strict),
                    **normalized_geometry(fruit.box, width, height, polygon),
                })
            return CombinedPrediction(rows, [
                {"crop": fruit.crop, "stage": fruit.stage, "main_conf": fruit.confidence,
                 "box": normalized_box(fruit.box, width, height)}
                for fruit in suppressed
            ], [defect_row(defect, width, height, damaged_conf, check_conf is not None and strict) for defect in unlinked])


def harvest_summary(detections):
    summary = {
        crop: dict.fromkeys((*STAGES, "ready", "not_ready", "check", "damaged", "defective", "possible_damage", "ready_to_harvest"), 0)
        for crop in CROPS
    }
    for detection in detections:
        counts = summary[detection["crop"]]
        counts[detection["stage"]] += 1
        counts[detection["status"]] += 1
        counts["defective"] += detection["defective"]
        counts["possible_damage"] += detection["possible_damage"]
        counts["ready_to_harvest"] += detection["status"] == "ready"
    return summary
