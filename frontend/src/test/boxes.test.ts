import { expect, it } from "vitest";
import { mapBox, smoothBoxes } from "../lib/boxes";
import type { Detection } from "../types/detection";
const image = { width: 200, height: 100 },
  view = { width: 100, height: 100 };
it("maps a letterboxed frame including both offsets", () =>
  expect(mapBox([0, 0, 1, 1], image, view, "contain")).toEqual([
    0, 25, 100, 75,
  ]));
it("maps the visible center of a cropped frame", () =>
  expect(mapBox([0.25, 0, 0.75, 1], image, view, "cover")).toEqual([
    0, 0, 100, 100,
  ]));
it("maps a tall cropped frame", () =>
  expect(
    mapBox([0, 0.25, 1, 0.75], { width: 100, height: 200 }, view, "cover"),
  ).toEqual([0, 0, 100, 100]));
const d: Detection = {
  veggie: "tomato",
  state: "ripe",
  confidence: 0.9,
  box_norm: [0, 0, 0.5, 0.5],
  box_px: [0, 0, 50, 50],
};
it("retains a box for one missed frame", () => {
  const first = smoothBoxes([], [d]);
  const missed = smoothBoxes(first, []);
  expect(missed[0].missed).toBe(1);
  expect(smoothBoxes(missed, [])).toEqual([]);
});
it("eases matched positions without mixing vegetables", () => {
  const first = smoothBoxes([], [d]);
  expect(
    smoothBoxes(first, [{ ...d, box_norm: [0.1, 0, 0.6, 0.5] }])[0].box_norm[0],
  ).toBeCloseTo(0.07);
  expect(smoothBoxes(first, [{ ...d, veggie: "pepper" }])).toHaveLength(2);
});
