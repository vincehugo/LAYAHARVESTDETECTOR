import { expect, it, vi } from "vitest";
import { defaults } from '../lib/settings';
import { drawOutlines, labelPosition, outlineLabel, outlineStatus, photoError } from "../lib/outlines";
import type { OutlineDetection } from "../types/outline";

const ripe: OutlineDetection = {
  id: 1,
  crop: "tomato", stage: "ripe", defective: false, main_conf: 0.91, defect_conf: null,
  defect_source: "none", possible_damage: false,
  box: [0.2, 0.2, 0.8, 0.8], shape_type: "ellipse", polygon: null,
  ellipse: { cx: 0.5, cy: 0.5, rx: 0.3, ry: 0.3, angle: 0 },
};

it("labels the four damage statuses", () => {
  const defective = { ...ripe, defective: true, defect_source: "main_model", defect_conf: 0.8 } as const;
  const possible = { ...ripe, possible_damage: true, defect_source: "defect_model", defect_conf: 0.8 } as const;
  const unlinked = { ...ripe, crop: null, stage: null, main_conf: null, defect_source: "defect_model", defect_conf: 0.8 } as const;
  expect(outlineStatus(ripe)).toBe("No damage flagged");
  expect(outlineStatus(defective)).toBe("Defective");
  expect(outlineStatus(possible)).toBe("Possible damage");
  expect(outlineStatus(unlinked)).toBe("Unlinked");
  expect(outlineLabel(ripe)).toBe("Tomato ripe 0.91");
  expect(outlineLabel(unlinked)).toBe("Defect (unlinked) 0.80");
});

it("applies the backend file limits before sending a photo", () => {
  expect(photoError({ type: "image/webp", size: 10 * 1024 * 1024 })).toBe("");
  expect(photoError({ type: "image/jpeg", size: 10 * 1024 * 1024 + 1 })).toContain("10 MB");
  expect(photoError({ type: "image/gif", size: 80 })).toContain("JPEG, PNG or WebP");
  expect(photoError({ type: "image/png", size: 0 })).toContain("empty");
});

it("draws one pill per fruit, clips linked spots and dashes only unlinked boxes", () => {
  const methods = ["clearRect","save","restore","setLineDash","strokeRect","beginPath","ellipse","stroke",
    "clip","arc","fill","fillText","roundRect"];
  const canvas = Object.fromEntries(methods.map(name => [name,vi.fn()]));
  canvas.measureText = vi.fn(() => ({width:80}));
  const ctx = canvas as unknown as CanvasRenderingContext2D;
  const fruit = {...ripe, status:"damaged" as const, linked_defects:[{box:ripe.box}]};
  drawOutlines(ctx,320,320,[fruit],defaults,null,[{box:ripe.box}]);
  expect(canvas.roundRect).toHaveBeenCalledTimes(1);
  expect(canvas.fillText.mock.calls.map(args => args[0])).toEqual(["1","1. Tomato - Damaged"]);
  expect(canvas.strokeRect).toHaveBeenCalledTimes(1);
  expect(canvas.clip).toHaveBeenCalledTimes(1);
  vi.clearAllMocks();
  drawOutlines(ctx,320,320,[fruit],{...defaults,spots:false,confidence:true},null,[{box:ripe.box}]);
  expect(canvas.stroke).toHaveBeenCalledTimes(1);
  expect(canvas.fillText.mock.calls.map(args => args[0])).toEqual(["1. Tomato - Damaged 0.91"]);
  expect(canvas.strokeRect).not.toHaveBeenCalled();
});

it("keeps label pills inside the displayed photo", () => {
  expect(labelPosition(190, 0, 60, 22, 200, 100)).toEqual([140, 0]);
  expect(labelPosition(15, 95, 60, 22, 200, 100)).toEqual([15, 73]);
  expect(labelPosition(15, 0, 60, 22, 200, 100, [[15, 0, 60, 22]])).toEqual([15, 24]);
});
