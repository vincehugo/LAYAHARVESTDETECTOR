import type { Box, Detection, Size } from "../types/detection";

export function mapBox(
  box: Box,
  image: Size,
  view: Size,
  fit: "contain" | "cover",
): Box {
  const ratios = [view.width / image.width, view.height / image.height];
  const scale = fit === "cover" ? Math.max(...ratios) : Math.min(...ratios);
  const w = image.width * scale,
    h = image.height * scale;
  const x = (view.width - w) / 2,
    y = (view.height - h) / 2;
  return [x + box[0] * w, y + box[1] * h, x + box[2] * w, y + box[3] * h];
}

export interface Track extends Detection {
  missed: number;
}
function overlap(a: Box, b: Box) {
  const area = (box: Box) => (box[2] - box[0]) * (box[3] - box[1]);
  const intersection =
    Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) *
    Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
  return intersection / (area(a) + area(b) - intersection || 1);
}
export function smoothBoxes(previous: Track[], incoming: Detection[]): Track[] {
  const unused = new Set(previous);
  const next = incoming.map((detection) => {
    let best: Track | undefined,
      score = 0.15;
    for (const track of unused) {
      if (track.veggie !== detection.veggie) continue;
      const match = overlap(track.box_norm, detection.box_norm);
      if (match > score) {
        best = track;
        score = match;
      }
    }
    if (!best) return { ...detection, missed: 0 };
    unused.delete(best);
    const old = best.box_norm;
    const box_norm = detection.box_norm.map(
      (v, i) => old[i] * 0.3 + v * 0.7,
    ) as Box;
    return { ...detection, box_norm, missed: 0 };
  });
  return [
    ...next,
    ...Array.from(unused)
      .filter((t) => t.missed < 1)
      .map((t) => ({ ...t, missed: t.missed + 1 })),
  ];
}
