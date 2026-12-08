"""Normalize combined detections and refine fruit boxes with MobileSAM."""

import logging
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parents[2]
SAM_WEIGHTS = ROOT / "models/mobile_sam.pt"
logger = logging.getLogger(__name__)


def normalized_box(box, width, height):
    return tuple(
        min(1.0, max(0.0, value / size))
        for value, size in zip(box, (width, height, width, height))
    )


def normalized_geometry(box, width, height, polygon=None):
    x1, y1, x2, y2 = normalized_box(box, width, height)
    return {
        "box": (x1, y1, x2, y2),
        "shape_type": "polygon" if polygon is not None else "ellipse",
        "polygon": polygon,
        "ellipse": {
            "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
            "rx": (x2 - x1) / 2, "ry": (y2 - y1) / 2,
            "angle": 0.0,
        },
    }


def mask_to_polygon(mask, box, width, height):
    """Return a normalized exterior polygon or None when the mask fails its box checks."""
    binary = (mask > 0).astype("uint8")
    if binary.shape != (height, width):
        binary = cv2.resize(binary, (width, height), interpolation=cv2.INTER_NEAREST)
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0 or not 0.35 <= cv2.countNonZero(binary) / (bw * bh) <= 1.05:
        return None
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)
    if x < x1 - bw * 0.10 or y < y1 - bh * 0.10 or x + w - 1 > x2 + bw * 0.10 or y + h - 1 > y2 + bh * 0.10:
        return None
    epsilon = 0.005 * cv2.arcLength(largest, closed=True)
    points = cv2.approxPolyDP(largest, epsilon, closed=True).reshape(-1, 2)
    if len(points) < 3 or not cv2.contourArea(points):
        return None
    if len(points) > 80:
        points = [points[i * len(points) // 80] for i in range(80)]
    return [(float(x) / width, float(y) / height) for x, y in points]


def load_sam():
    from ultralytics import SAM

    path = SAM_WEIGHTS if SAM_WEIGHTS.is_file() else ROOT / SAM_WEIGHTS.name
    try:
        if not path.is_file():
            raise FileNotFoundError(SAM_WEIGHTS)
        return SAM(str(path))
    except Exception as error:
        logger.warning(
            "MobileSAM could not load (%s). Using ellipses. Place mobile_sam.pt at %s and restart.",
            error, SAM_WEIGHTS,
        )
        return None


def refine_fruits(frame, boxes, sam, device):
    polygons = [None] * len(boxes)
    if sam is None or not boxes:
        return polygons
    result, = sam.predict(frame, bboxes=[list(box) for box in boxes], device=device, conf=0.0, verbose=False)
    if result.masks is not None and result.boxes is not None:
        height, width = frame.shape[:2]
        masks = result.masks.data.cpu().numpy()
        # MobileSAM retains the original prompt index in cls, even after filtering masks.
        for mask, prompt_id in zip(masks, result.boxes.cls.cpu().tolist()):
            index = int(prompt_id)
            if 0 <= index < len(boxes):
                polygons[index] = mask_to_polygon(mask, boxes[index], width, height)
    return polygons
