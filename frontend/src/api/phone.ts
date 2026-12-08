import type { Analysis, Box, Size } from "../types/detection";
import type { AnalyzePayload, BoxDetection, Verdict } from "../types/api";
import type { OutlineAnalysis } from "../types/outline";
import { cropName, NO_FRUIT } from "../lib/constants";

export function liveRows(data: BoxDetection[] | OutlineAnalysis, size: Size): BoxDetection[] {
  if (Array.isArray(data)) return data;
  return data.detections.flatMap(item => item.crop ? [{
    label: item.crop, conf: item.main_conf ?? 0,
    box: item.box.map((v, i) => v * (i % 2 ? size.height : size.width)) as Box,
  }] : []);
}

export function normalizeReport(data: AnalyzePayload | Analysis, size: Size): AnalyzePayload {
  if ("fruits" in data) return data;
  const fruits = data.items.map(item => ({
    label: item.veggie, conf: item.confidence, defects: [],
    box: item.box_norm.map((v, i) => v * (i % 2 ? size.height : size.width)) as Box,
  }));
  const verdicts = data.items.map(item => ({
    crop: item.veggie,
    verdict: (item.damaged ? "damaged" : item.low_confidence ? "retake" : item.ready ? "ready" : "not_ready") as Verdict,
  }));
  const counts: AnalyzePayload["counts"] = [];
  for (const row of verdicts) {
    const found = counts.find(entry => entry.crop === row.crop && entry.verdict === row.verdict);
    if (found) found.count++;
    else counts.push({ ...row, count: 1 });
  }
  return { fruits, verdicts, counts, defect_boxes: [], summary: data.summary };
}

export function combinedReport(data: OutlineAnalysis, size: Size): AnalyzePayload {
  function pixelBox(box: Box): Box {
    return box.map((value, axis) => value * (axis % 2 ? size.height : size.width)) as Box;
  }
  const fruits = data.detections.flatMap(item => item.crop && item.stage && item.status ? [{
    label: item.crop, stage: item.stage, status: item.status, conf: item.main_conf ?? 0,
    box: pixelBox(item.box),
    defects: (item.linked_defects ?? []).map(defect => ({
      label: defect.defect_source === "main_model" ? "chili_defect" : "defect",
      conf: defect.confidence, status: defect.status, box: pixelBox(defect.box),
    })),
  }] : []);
  const report: AnalyzePayload = {
    fruits, detection: data,
    defect_boxes: data.unlinked_defects.map(defect => ({label: "defect", conf: defect.confidence, box: pixelBox(defect.box)})),
    verdicts: fruits.map(fruit => ({crop: fruit.label, verdict: fruit.status})),
    counts: Object.entries(data.summary).flatMap(([crop, counts]) =>
      (["ready", "not_ready", "check", "damaged"] as const).flatMap(verdict => counts[verdict] ? [{crop, verdict, count: counts[verdict]}] : [])),
    summary: "",
  };
  report.summary = farmerSummary(report);
  return report;
}

export function otherDamageSpots(count: number) {
  return count ? `${count} other possible damage ${count === 1 ? "spot" : "spots"} in the photo.` : "";
}

export function farmerSummary(report: AnalyzePayload) {
  if (!report.fruits.length) return NO_FRUIT;
  const statuses = fruitVerdicts(report);
  const counts = (v: Verdict) => statuses.filter(status => status === v).length;
  const crops = [...new Set(report.fruits.map(fruit => cropName(fruit.label).toLowerCase()))];
  const crop = crops.length === 1 ? crops[0] : "fruit";
  const plural = crop === "tomato" ? "tomatoes" : crop === "chili" ? "chilies" : crop === "fruit" ? "fruit" : crop + "s";
  let named = false;
  function phrase(status: Verdict, singular: string, multiple: string) {
    const n = counts(status);
    if (!n) return "";
    const subject = named ? String(n) : n + " " + (n === 1 ? crop : plural);
    named = true;
    return subject + " " + (n === 1 ? singular : multiple);
  }
  const harvest = [phrase("ready", "looks ready to pick", "look ready to pick"),
    phrase("not_ready", "may need more time", "may need more time")];
  const damage = [phrase("damaged", "looks damaged", "look damaged"),
    phrase("check", "needs a damage check", "need a damage check"),
    phrase("retake", "needs a clearer photo", "need a clearer photo")];
  return [harvest, damage].map(group => group.filter(Boolean).join(", ")).filter(Boolean).map(s => s + ".").join(" ");
}

// Multiple fruit of the same crop consume their corresponding verdicts in response order.
export function fruitVerdicts(report: AnalyzePayload): Verdict[] {
  const verdicts = [...report.verdicts];
  return report.fruits.map(fruit => {
    const index = verdicts.findIndex(row => cropName(row.crop) === cropName(fruit.label));
    const fallback = index < 0 ? "retake" : verdicts.splice(index, 1)[0].verdict;
    return fruit.status ?? fallback;
  });
}

