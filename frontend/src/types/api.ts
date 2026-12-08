import type { Box, Size } from "./detection";

export type FruitStatus = "ready" | "not_ready" | "check" | "damaged";
export type Verdict = FruitStatus | "retake";
export interface BoxDetection { label: string; conf: number; box: Box }
export interface Fruit extends BoxDetection {
  defects: (BoxDetection & { status?: "check" | "damaged" })[];
  status?: Verdict;
  stage?: "unripe" | "half" | "ripe";
}
export interface CropVerdict { crop: string; verdict: Verdict }
export interface AnalyzePayload {
  detection?: import('./outline').OutlineAnalysis;
  fruits: Fruit[];
  defect_boxes: BoxDetection[];
  verdicts: CropVerdict[];
  counts: (CropVerdict & { count: number })[];
  summary: string;
}
export interface ScanRecord {
  id: string;
  created: number;
  image: string;
  size: Size;
  report: AnalyzePayload;
  detectionKey?: string;
}
export type Screen = "scan" | "result" | "history" | "guide";

