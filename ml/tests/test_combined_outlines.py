from types import SimpleNamespace

import cv2
import pytest

from ml.scripts.combined_outlines import mask_to_polygon, normalized_geometry, refine_fruits


def mask_of(rows, cols):
    mask = cv2.UMat(100, 100, cv2.CV_8UC1).get()
    mask.fill(0)
    mask[rows, cols] = 1
    return mask


@pytest.mark.parametrize(("rows", "cols"), [
    (slice(33, 38), slice(33, 38)),   # Too small.
    (slice(28, 72), slice(28, 72)),   # Too large despite being within the extension limit.
    (slice(32, 62), slice(24, 56)),   # Good area, but exceeds the box extension limit.
    (slice(0, 0), slice(0, 0)),       # Empty.
])
def test_invalid_masks_fall_back_to_a_normalized_ellipse(rows, cols):
    box = (30, 30, 70, 70)
    polygon = mask_to_polygon(mask_of(rows, cols), box, 100, 100)
    assert polygon is None
    geometry = normalized_geometry(box, 100, 100, polygon)
    assert geometry["shape_type"] == "ellipse"
    assert geometry["polygon"] is None
    assert geometry["ellipse"] == pytest.approx({"cx": 0.5, "cy": 0.5, "rx": 0.2, "ry": 0.2, "angle": 0})


def test_largest_contour_is_normalized_and_keeps_ellipse_geometry():
    mask = mask_of(slice(34, 66), slice(34, 66))
    mask[30:32, 30:32] = 1
    box = (30, 30, 70, 70)
    polygon = mask_to_polygon(mask, box, 100, 100)
    assert set(polygon) == {(0.34, 0.34), (0.34, 0.65), (0.65, 0.65), (0.65, 0.34)}
    geometry = normalized_geometry(box, 100, 100, polygon)
    assert geometry["shape_type"] == "polygon" and geometry["ellipse"]["cx"] == geometry["ellipse"]["cy"] == 0.5


def test_contour_point_limit():
    mask = mask_of(slice(0, 0), slice(0, 0))
    cv2.circle(mask, (50, 50), 34, 1, -1)
    polygon = mask_to_polygon(mask, (16, 16, 84, 84), 100, 100)
    assert 3 <= len(polygon) <= 80


def test_one_sam_call_preserves_remaining_prompt_indices():
    mask = mask_of(slice(34, 66), slice(34, 66))
    calls = []

    class Sam:
        def predict(self, frame, **options):
            calls.append(options["bboxes"])
            data = SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: [mask]))
            cls = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: [1]))
            return [SimpleNamespace(masks=SimpleNamespace(data=data), boxes=SimpleNamespace(cls=cls))]

    boxes = [(0, 0, 20, 20), (30, 30, 70, 70)]
    first, second = refine_fruits(mask, boxes, Sam(), 0)
    assert calls == [[[0, 0, 20, 20], [30, 30, 70, 70]]]
    assert first is None and second
    assert refine_fruits(mask, boxes, None, 0) == [None, None]
