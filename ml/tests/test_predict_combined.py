from collections import Counter
import csv
from io import StringIO
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from ml.scripts import combined_inference as combined
from ml.scripts import predict_combined as cli
from ml.scripts.combined_inference import Defect, Fruit, link_defects


def fruit(box=(0, 0, 10, 10)):
    return Fruit(box, "chili", "ripe", 0.85)


@pytest.mark.parametrize(("winner_box", "duplicate_box"), [
    ((0, 0, 100, 100), (0, 0, 80, 100)),   # IoU 0.8.
    ((0, 0, 80, 100), (20, 0, 100, 100)),  # IoU 0.6, smaller-box coverage 0.75.
    ((0, 0, 100, 100), (15, 15, 30, 30)),  # Containment with low IoU.
])
def test_suppresses_cross_crop_duplicates_by_confidence(winner_box, duplicate_box):
    winner = Fruit(winner_box, "tomato", "ripe", 0.66)
    duplicate = Fruit(duplicate_box, "bellpepper", "ripe", 0.57)
    assert combined.suppress_fruit_duplicates([duplicate, winner]) == ([winner], [duplicate])


def test_keeps_adjacent_fruit():
    left, right = fruit(), fruit((10, 0, 20, 10))
    assert combined.suppress_fruit_duplicates([left, right]) == ([left, right], [])


def test_defect_straddling_fruit_goes_to_better_overlap():
    defect = Defect((6, 0, 12, 10), 0.8, "defect_model")
    fruits = [fruit((9, 0, 19, 10)), fruit()]
    assert link_defects(fruits, [defect]) == ([[], [defect]], [])


def test_tied_coverage_prefers_smaller_fruit():
    defect = Defect((4, 4, 5, 5), 0.8, "defect_model")
    fruits = [fruit(), fruit((3, 3, 7, 7))]
    assert link_defects(fruits, [defect]) == ([[], [defect]], [])


@pytest.mark.parametrize("box", [
    (-5, -5, 15, 15),   # Too large even though its center is inside.
    (8, 0, 14, 10),     # Center lies outside.
    (2, 2, 2, 4),       # Zero area.
])
def test_rejected_defects_are_unlinked(box):
    defect = Defect(box, 0.8, "defect_model")
    assert link_defects([fruit()], [defect]) == ([[]], [defect])


def test_center_must_be_inside_even_if_threshold_would_allow_link():
    defect = Defect((8, 0, 14, 10), 0.8, "defect_model")
    assert link_defects([fruit()], [defect], 0.30) == ([[]], [defect])


def test_default_coverage_is_inclusive_and_configurable():
    defect = Defect((8, 0, 12, 10), 0.8, "defect_model")
    assert link_defects([fruit()], [defect]) == ([[defect]], [])
    assert link_defects([fruit()], [defect], 0.51) == ([[]], [defect])


@pytest.fixture
def fake_models(monkeypatch):
    main, defect = Mock(), Mock()
    loader = Mock(side_effect={combined.MAIN_WEIGHTS: main, combined.DEFECT_WEIGHTS: defect}.__getitem__)
    monkeypatch.setattr(combined, "load_model", lambda path, _: loader(path))
    monkeypatch.setattr(combined, "select_device", lambda _: "cpu")
    monkeypatch.setattr(combined, "detections", iter)
    return main, defect, loader


@pytest.mark.parametrize(("main_hit", "defect_hit", "source", "defect_conf"), [
    (True, False, "main_model", "0.520000"),
    (False, True, "defect_model", "0.900000"),
    (True, True, "main_model", "0.900000"),
    (False, False, "none", ""),
])
def test_damage_status_csv_color_and_harvest_counts(fake_models, main_hit, defect_hit, source, defect_conf):
    main, defect, _ = fake_models
    box = (10, 10, 100, 90)
    main_rows = [("chili_ripe", box, 0.85)]
    if main_hit:
        main_rows.append(("chili_defect", box, 0.52))
    main.predict.return_value = [main_rows]
    defect.predict.return_value = [[("defect", box, 0.90)] if defect_hit else []]
    detector = combined.CombinedDetector()
    possible_damage = defect_hit and not main_hit

    for strict in (False, True):
        frame = np.zeros((128, 416, 3), dtype=np.uint8)
        counts = {crop: Counter() for crop in combined.CROPS}
        output = StringIO()
        writer = csv.writer(output)
        writer.writerow(cli.FIELDS)
        assert cli.process_frame(cv2, frame, "chili.jpg", 0, writer, counts, detector, "none", strict=strict) == (0, 0, 1)
        output.seek(0)
        row, = csv.DictReader(output)
        assert row["defective"] == str(main_hit)
        assert row["possible_damage"] == str(possible_damage)
        assert row["defect_source"] == source
        assert row["defect_conf"] == defect_conf
        assert row["defect_count"] == str(main_hit + defect_hit)
        assert tuple(frame[10, 10]) == (cli.DEFECTIVE if main_hit or (strict and defect_hit) else cli.HEALTHY)
        assert counts["chili"]["ripe"] == 1
        assert counts["chili"]["defective"] == int(main_hit)
        assert counts["chili"]["possible_damage"] == int(possible_damage)
        assert counts["chili"]["ready_to_harvest"] == int(not main_hit and not (strict and possible_damage))

    assert defect.predict.call_args.kwargs["conf"] == pytest.approx(0.35)


@pytest.mark.parametrize(("check", "damaged", "status", "highest"), [
    (.35, .60, "damaged", .70),
    (.35, .75, "check", .70),
    (.75, .85, "ready", None),
])
def test_photo_thresholds_apply_to_both_defect_sources(fake_models, check, damaged, status, highest):
    main, defect, _ = fake_models
    box = (0, 0, 10, 10)
    main.predict.return_value = [[("tomato_ripe", box, .9), ("chili_defect", box, .70)]]
    defect.predict.return_value = [[("defect", box, .48)]]
    prediction = combined.CombinedDetector().predict(
        np.zeros((16, 16, 3), dtype=np.uint8), check_conf=check, damaged_conf=damaged
    )
    row, = prediction.detections
    assert row["status"] == status
    assert row["damage_conf"] == highest
    assert len(row["linked_defects"]) == (2 if highest is not None else 0)


def test_main_only_skips_loading_and_running_defect_model(fake_models):
    main, defect, loader = fake_models
    box = (0, 0, 10, 10)
    main.predict.return_value = [[("chili_ripe", box, 0.9), ("chili_defect", box, 0.8)]]
    row, = combined.CombinedDetector(defect_mode="main_only").predict(np.zeros((16, 16, 3), dtype=np.uint8)).detections
    loader.assert_called_once_with(combined.MAIN_WEIGHTS)
    defect.predict.assert_not_called()
    assert row["defective"] and row["defect_source"] == "main_model"


def test_request_overrides_do_not_leak_into_later_predictions(fake_models):
    main, defect, _ = fake_models
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    main.predict.return_value = defect.predict.return_value = [[]]
    detector = combined.CombinedDetector()
    detector.predict(frame, conf_main=0.75, conf_defect=0.82)
    assert main.predict.call_args.kwargs["conf"] == 0.75
    assert defect.predict.call_args.kwargs["conf"] == pytest.approx(0.82)
    detector.predict(frame, defect_mode="main_only")
    assert defect.predict.call_count == 1
    detector.predict(frame)
    assert main.predict.call_args.kwargs["conf"] == 0.40
    assert defect.predict.call_args.kwargs["conf"] == pytest.approx(0.35)


def test_unlinked_boxes_keep_their_source_without_marking_fruit(fake_models):
    main, defect, _ = fake_models
    main.predict.return_value = [[("chili_defect", (0, 0, 10, 10), 0.8)]]
    defect.predict.return_value = [[("defect", (10, 10, 15, 15), 0.9)]]
    prediction = combined.CombinedDetector().predict(np.zeros((16, 16, 3), dtype=np.uint8))
    assert not prediction.detections
    assert {row["defect_source"] for row in prediction.unlinked_defects} == {"main_model", "defect_model"}


def test_suppression_precedes_linking_and_harvest_summary(fake_models):
    main, defect, _ = fake_models
    main.predict.return_value = [[
        ("bellpepper_ripe", (10, 10, 82, 100), 0.57),
        ("tomato_ripe", (10, 10, 100, 100), 0.66),
    ]]
    defect.predict.return_value = [[
        ("defect", (12, 12, 16, 16), 0.78),
        ("defect", (94, 90, 98, 98), 0.92),
    ]]
    prediction = combined.CombinedDetector().predict(np.zeros((128, 128, 3), dtype=np.uint8))
    row, = prediction.detections
    duplicate, = prediction.suppressed
    assert duplicate["crop"] == "bellpepper" and duplicate["main_conf"] == 0.57
    assert row["crop"] == "tomato"
    assert row["defect_count"] == 2 and row["defect_conf"] == 0.92
    assert row["possible_damage"] and not row["defective"]
    summary = combined.harvest_summary(prediction.detections)
    assert summary["tomato"]["ready"] == 0 and summary["tomato"]["damaged"] == 1
    assert summary["bellpepper"]["ready_to_harvest"] == 0


def test_detector_link_override_does_not_change_later_predictions(fake_models):
    main, defect, _ = fake_models
    main.predict.return_value = [[("chili_ripe", (0, 0, 10, 10), 0.9)]]
    defect.predict.return_value = [[("defect", (8, 0, 12, 10), 0.9)]]
    detector = combined.CombinedDetector()
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    assert len(detector.predict(frame, link_threshold=0.51).unlinked_defects) == 1
    row, = detector.predict(frame).detections
    assert row["possible_damage"] and row["defect_count"] == 1


@pytest.mark.parametrize(("stage", "confidence", "strict", "expected"), [
    ("ripe", None, True, "ready"),
    ("half", None, True, "not_ready"),
    ("unripe", None, True, "not_ready"),
    ("ripe", 0.349, True, "ready"),
    ("ripe", 0.35, True, "check"),
    ("ripe", float(np.float32(0.35)), True, "check"),
    ("ripe", 0.5999, True, "check"),
    ("ripe", 0.60, True, "damaged"),
    ("unripe", 0.76, True, "damaged"),
    ("ripe", 0.76, False, "ready"),
    ("unripe", 0.76, False, "not_ready"),
])
def test_damage_status_and_boundaries(fake_models, stage, confidence, strict, expected):
    main, defect, _ = fake_models
    main.predict.return_value = [[(f"tomato_{stage}", (0, 0, 10, 10), 0.8)]]
    defect.predict.return_value = [[("defect", (2, 2, 4, 4), confidence)] if confidence is not None else []]
    prediction = combined.CombinedDetector().predict(np.zeros((16, 16, 3), dtype=np.uint8), strict=strict)
    row, = prediction.detections
    assert row["stage"] == stage and row["status"] == expected
    counts = combined.harvest_summary(prediction.detections)["tomato"]
    assert counts[expected] == 1
    assert sum(counts[key] for key in ("ready", "not_ready", "check", "damaged")) == 1
    assert counts["ready_to_harvest"] == (expected == "ready")
    if confidence is not None and confidence >= float(np.float32(0.35)):
        assert row["damage_conf"] == confidence
        assert row["linked_defects"][0]["status"] == ("damaged" if confidence >= 0.6 else "check")
