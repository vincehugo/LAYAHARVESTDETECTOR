import type { Box, Size } from "./detection";

export type Crop = "tomato" | "chili" | "bellpepper";
import type { FruitStatus } from "./api";
export type Stage = "unripe" | "half" | "ripe";
export type OutlineMode = "box" | "ellipse" | "polygon";
export type ApiOutline = "none" | "ellipse" | "sam";
export type Point = [number, number];

export interface DamageDetection {
  defect_source: "main_model" | "defect_model";
  confidence: number;
  status: "check" | "damaged";
  box: Box;
}

export interface OutlineDetection {
  id: number;
  crop: Crop | null;
  stage: Stage | null;
  status?: FruitStatus;
  damage_conf?: number | null;
  linked_defects?: DamageDetection[];
  defective: boolean;
  possible_damage: boolean;
  defect_source: "main_model" | "defect_model" | "none";
  main_conf: number | null;
  defect_conf: number | null;
  box: Box;
  shape_type: "polygon" | "ellipse";
  polygon: Point[] | null;
  ellipse: { cx: number; cy: number; rx: number; ry: number; angle: number };
}

export type HarvestCounts = Record<Stage | FruitStatus | "defective" | "possible_damage" | "ready_to_harvest", number>;

export interface OutlineAnalysis {
  image: Size;
  detections: OutlineDetection[];
  unlinked_defects: DamageDetection[];
  summary: Record<Crop, HarvestCounts>;
  timing_ms: number;
  thresholds: import('../lib/settings').Thresholds;
  sam_available: boolean;
  sam_fallbacks: number;
}

export interface CombinedHealth {
  status: "ok" | "degraded";
  models_loaded: boolean;
  device: string | null;
}
