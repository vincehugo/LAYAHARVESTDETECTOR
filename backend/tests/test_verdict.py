import pytest

from backend.app.schemas import RawDetection
from backend.app.services.verdict import build_verdict, parse_class


def make_detection(name: str, confidence: float = 0.9, x: float = 10, y: float = 10) -> RawDetection:
    return {
        "class_name": name,
        "confidence": confidence,
        "box_norm": (x / 100, y / 100, (x + 10) / 100, (y + 10) / 100),
        "box_px": (x, y, x + 10, y + 10),
    }


@pytest.mark.parametrize(("name", "parsed"), [
    ("tomato_ripe", ("tomato", "ripe")),
    ("chili_unripe", ("chili", "unripe")),
    ("pepper_ripe", ("pepper", "ripe")),
    ("tomato_damaged", ("tomato", "damaged")),
    ("chili_damaged", ("chili", "damaged")),
    ("pepper_damaged", ("pepper", "damaged")),
])
def test_parse_class(name, parsed):
    assert parse_class(name) == parsed


@pytest.mark.parametrize("name", ["pepper", "lettuce_ripe", "bell_pepper_ripe", "tomato_raw"])
def test_parse_class_rejects_unsupported_names(name):
    with pytest.raises(ValueError):
        parse_class(name)


@pytest.mark.parametrize(("names", "overall"), [
    (["pepper_ripe", "tomato_ripe"], "ready"),
    (["chili_unripe"], "not_ready"),
    (["pepper_ripe", "pepper_unripe"], "mixed"),
    (["pepper_damaged", "tomato_damaged"], "damaged"),
    (["tomato_damaged", "pepper_ripe"], "ready"),
    (["tomato_damaged", "chili_unripe"], "not_ready"),
    (["tomato_damaged", "tomato_ripe", "tomato_unripe"], "mixed"),
    ([], "retake"),
])
def test_overall_verdict(names, overall):
    verdict = build_verdict([make_detection(name) for name in names], 0.4, 0.6)
    assert verdict["overall"] == verdict["message_key"] == overall
    assert verdict["message"]


def test_damaged_flags_and_counts():
    detections = [
        make_detection("tomato_damaged", 0.55),
        make_detection("tomato_ripe"),
        make_detection("tomato_unripe"),
        make_detection("pepper_damaged", 0.39),
    ]
    verdict = build_verdict(detections, 0.4, 0.6)
    assert verdict["damaged_count"] == 1
    assert verdict["per_veggie"] == {"tomato": {"total": 3, "ready": 1, "not_ready": 1, "damaged": 1}}
    assert [(item["ready"], item["damaged"]) for item in verdict["items"]] == [
        (False, True), (True, False), (False, False),
    ]
    assert verdict["items"][0]["low_confidence"] is True
    assert build_verdict(detections[-1:], 0.4, 0.6)["overall"] == "retake"


def test_all_six_legacy_classes_keep_existing_verdicts():
    names = [f"{veggie}_{state}" for veggie in ("tomato", "chili", "pepper") for state in ("ripe", "unripe")]
    verdict = build_verdict([make_detection(name) for name in names], 0.4, 0.6)
    assert verdict["overall"] == "mixed"
    assert verdict["damaged_count"] == 0
    assert [item["ready"] for item in verdict["items"]] == [True, False] * 3
    assert not any(item["damaged"] for item in verdict["items"])


def test_threshold_low_confidence_sorting_and_totals():
    detections = [
        make_detection("tomato_unripe", 0.39, 1, 0),
        make_detection("pepper_ripe", 0.6, 20, 8),
        make_detection("chili_ripe", 0.4, 10, 20),
        make_detection("pepper_unripe", 0.59, 10, 5),
    ]
    verdict = build_verdict(detections, 0.4, 0.6)
    items = verdict["items"]
    assert [(item["veggie"], item["state"]) for item in items] == [
        ("pepper", "unripe"), ("chili", "ripe"), ("pepper", "ripe"),
    ]
    assert [item["low_confidence"] for item in items] == [True, True, False]
    assert [item["ready"] for item in items] == [False, True, True]
    assert verdict["per_veggie"] == {
        "pepper": {"total": 2, "ready": 1, "not_ready": 1, "damaged": 0},
        "chili": {"total": 1, "ready": 1, "not_ready": 0, "damaged": 0},
    }
    assert build_verdict(detections[:1], 0.4, 0.6)["overall"] == "retake"
