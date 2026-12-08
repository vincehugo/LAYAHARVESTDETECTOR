export type Veggie = "tomato" | "chili" | "pepper";
export type State = "ripe" | "unripe" | "damaged";
export type Overall = "ready" | "not_ready" | "mixed" | "damaged" | "retake";
export type Box = [number, number, number, number];
export interface Size {
  width: number;
  height: number;
}
export interface Detection {
  veggie: Veggie;
  state: State;
  confidence: number;
  box_norm: Box;
  box_px: Box;
}
export interface Item extends Detection {
  ready: boolean;
  damaged: boolean;
  low_confidence: boolean;
}
export interface Detected {
  image: Size;
  detections: Detection[];
  inference_ms: number;
}
export interface VeggieCounts {
  total: number;
  ready: number;
  not_ready: number;
  damaged: number;
}
export interface Analysis {
  image: Size;
  overall: Overall;
  items: Item[];
  per_veggie: Partial<Record<Veggie, VeggieCounts>>;
  damaged_count: number;
  summary: string;
  summary_source: "llm" | "template";
  inference_ms: number;
  llm_ms: number;
}
export interface Health {
  status: string;
  model_loaded: boolean;
  classes: string[];
  ollama_reachable: boolean;
  ollama_model_available: boolean;
}
