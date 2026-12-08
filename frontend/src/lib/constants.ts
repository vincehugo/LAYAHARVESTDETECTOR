import type { Verdict } from "../types/api";
export const FRAME_WIDTH = 640;
export const JPEG_QUALITY = 0.7;
export const FIELD_IMAGE = "/tomato-vine.webp";
export const HISTORY_KEY = "harvest-lens.scans.v1";
export const NO_FRUIT = "No fruit found. Try a closer, brighter photo.";
export const verdictInfo: Record<Verdict, { label: string; detail: string }> = {
  ready: { label: "Ready to harvest", detail: "The crop has reached its picking stage." },
  not_ready: { label: "Not ready", detail: "Leave it growing and check again later." },
  check: { label: "Check for damage", detail: "Inspect the marked area before picking." },
  damaged: { label: "Damaged", detail: "Set this fruit aside for a closer look." },
  retake: { label: "Retake photo", detail: "Frame the fruit clearly and scan again." },
};
export const verdictColors: Record<Verdict, string> = {
  ready: "#74d48b", not_ready: "#d9dfdd", check: "#ffbf50", damaged: "#ff7770", retake: "#d9dfdd",
};
export function cropName(label: string) {
  const crop = label.replace(/[_ ](ripe|unripe|half|damaged|defect)$/i, "").replace(/_/g, " ");
  if (/^(bell ?pepper|pepper)$/i.test(crop)) return "Bell pepper";
  return crop.charAt(0).toUpperCase() + crop.slice(1);
}

