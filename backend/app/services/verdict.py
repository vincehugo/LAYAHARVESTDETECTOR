from typing import TypedDict, cast

from ..schemas import Detection, Overall, RawDetection, State, Veggie, VeggieCounts, VerdictItem

VEGETABLES = {"tomato", "chili", "pepper"}
STATES = {"ripe", "unripe", "damaged"}
MESSAGES = {
    "ready": "All detected vegetables are ready to pick.",
    "not_ready": "The detected vegetables should wait.",
    "mixed": "Some detected vegetables are ready to pick, and others should wait.",
    "damaged": "All detected vegetables look damaged. Set them aside.",
    "retake": "No vegetable found. Move closer, use good light, and try again.",
}


class Verdict(TypedDict):
    items: list[VerdictItem]
    per_veggie: dict[Veggie, VeggieCounts]
    damaged_count: int
    overall: Overall
    message_key: str
    message: str


def parse_class(name: str) -> tuple[Veggie, State]:
    parts = name.rsplit("_", 1)
    if len(parts) != 2 or parts[0] not in VEGETABLES or parts[1] not in STATES:
        raise ValueError(f"Unsupported vegetable class: {name}")
    return cast(Veggie, parts[0]), cast(State, parts[1])


def filter_detections(detections: list[RawDetection], conf_threshold: float) -> list[Detection]:
    kept = []
    for detection in detections:
        if detection["confidence"] < conf_threshold:
            continue
        try:
            veggie, state = parse_class(detection["class_name"])
        except ValueError:
            continue
        kept.append(Detection(
            veggie=veggie,
            state=state,
            confidence=detection["confidence"],
            box_norm=detection["box_norm"],
            box_px=detection["box_px"],
        ))
    return sorted(kept, key=lambda detection: detection["box_px"][:2])


def build_verdict(
    detections: list[RawDetection], conf_threshold: float, uncertain_below: float
) -> Verdict:
    items = []
    per_veggie: dict[Veggie, VeggieCounts] = {}
    for detection in filter_detections(detections, conf_threshold):
        ready = detection["state"] == "ripe"
        damaged = detection["state"] == "damaged"
        item: VerdictItem = {
            **detection,
            "ready": ready,
            "damaged": damaged,
            "low_confidence": detection["confidence"] < uncertain_below,
        }
        items.append(item)
        counts = per_veggie.setdefault(
            detection["veggie"], {"total": 0, "ready": 0, "not_ready": 0, "damaged": 0}
        )
        counts["total"] += 1
        if damaged:
            counts["damaged"] += 1
        elif ready:
            counts["ready"] += 1
        else:
            counts["not_ready"] += 1

    damaged_count = sum(counts["damaged"] for counts in per_veggie.values())
    ready_count = sum(counts["ready"] for counts in per_veggie.values())
    undamaged_count = len(items) - damaged_count
    overall: Overall
    if not items:
        overall = "retake"
    elif not undamaged_count:
        overall = "damaged"
    elif ready_count == undamaged_count:
        overall = "ready"
    elif ready_count:
        overall = "mixed"
    else:
        overall = "not_ready"
    return {
        "items": items,
        "per_veggie": per_veggie,
        "damaged_count": damaged_count,
        "overall": overall,
        "message_key": overall,
        "message": MESSAGES[overall],
    }
