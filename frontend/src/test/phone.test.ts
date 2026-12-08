import { expect, it } from "vitest";
import { liveRows, normalizeReport, fruitVerdicts, farmerSummary } from "../api/phone";
import { sample } from "../api/mock";
import type { BoxDetection } from "../types/api";

it("keeps pixel coordinates from the phone API and rescales the existing backend", () => {
  const size = {width:320,height:160};
  const boxes: BoxDetection[] = [{label:"chili",conf:.91,box:[12,30,55,62]}];
  expect(liveRows(boxes,size)).toEqual(boxes);
  const report = normalizeReport(sample("damaged_tomato"),size);
  expect(report.fruits[0].box).toEqual(sample("damaged_tomato").items[0].box_norm.map((v,i) => v*(i%2?160:320)));
  expect(fruitVerdicts(report)).toEqual(["damaged","not_ready"]);
});
it("matches repeated crops to individual verdicts and keeps unmatched fruit uncertain", () => {
  const report = normalizeReport(sample("tomato"),{width:640,height:640});
  report.fruits.push(report.fruits[0], report.fruits[0]);
  report.verdicts.push({crop:"tomato",verdict:"not_ready"});
  expect(fruitVerdicts(report)).toEqual(["ready","not_ready","retake"]);
});

it("summarizes each verdict once in at most two sentences", () => {
  const report = normalizeReport(sample("tomato"), {width:640,height:640});
  const fruit = report.fruits[0];
  report.fruits = (["ready","ready","damaged","check","not_ready"] as const).map(status => ({...fruit,status}));
  expect(farmerSummary(report)).toBe("2 tomatoes look ready to pick, 1 may need more time. 1 looks damaged, 1 needs a damage check.");
});

import { coverRegion } from "../lib/frame";
it("crops a landscape sensor to the same region visible in the portrait viewfinder", () => {
  const [x1, y1, x2, y2] = coverRegion(1920, 1080, 390, 844);
  expect(y1).toBe(0);
  expect(y2).toBe(1);
  expect(x1).toBeCloseTo(1 - x2);
  expect((x2 - x1) * 1920 / 1080).toBeCloseTo(390 / 844);
});
