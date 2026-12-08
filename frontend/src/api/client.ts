import { apiOutline } from "../lib/outlines";
import { defaults, type Settings, type Thresholds } from "../lib/settings";
import type { AnalyzePayload, BoxDetection } from "../types/api";
import type { Box, Size } from "../types/detection";
import { combinedReport, liveRows, normalizeReport } from "./phone";
import type { Analysis, Detected, Health } from "../types/detection";
import type { ApiOutline, CombinedHealth, OutlineAnalysis } from "../types/outline";
import { mockHealth, sample, type Scene } from "./mock";
export const mockMode = import.meta.env.VITE_USE_MOCK === "true" || import.meta.env.VITE_MOCK === "1";
export const mockState = mockMode
  ? new URLSearchParams(globalThis.location?.search).get("mockState")
  : null;
const base = (import.meta.env.VITE_API_URL || import.meta.env.VITE_API_BASE || "").replace(/\/+$/, "");
export function errorMessage(status: number): string {
  switch (status) {
    case 413:
      return "Photo too large. Choose a smaller image and try again.";
    case 415:
      return "This image format is unsupported. Choose a JPEG, PNG or WebP photo.";
    case 400:
      return "The photo could not be read. Take another or choose a different image.";
    case 500:
      return "The laptop could not finish this scan. Try another photo.";
    case 503:
      return "The detector is unavailable. Check the model weights on the laptop.";
    default:
      return "Cannot reach the laptop. Join its hotspot and check that the backend is running.";
  }
}

export function analyzeOutline(file: Blob, signal: AbortSignal, outline: ApiOutline, confMain: number, check: number, damaged = .75) {
  return request<OutlineAnalysis>(detectRoute(outline, confMain, check, damaged), signal, file);
}

function detectRoute(outline: ApiOutline, main: number, check: number, damaged: number) {
  const query = new URLSearchParams({outline, conf_main: String(main), check_conf: String(check), damaged_conf: String(damaged), defect_mode: "both"});
  return "/api/detect?" + query;
}

export function combinedHealth(signal: AbortSignal) {
  return request<CombinedHealth>("/health", signal);
}

export async function submitFeedback(photo: Blob, detection: OutlineAnalysis, fruitId: number, correction: string) {
  const body = new FormData();
  body.append("file", photo, photo instanceof File ? photo.name : "scan");
  body.append("detections", JSON.stringify(detection));
  body.append("fruit_id", String(fruitId));
  body.append("correction", correction);
  const response = await fetch(base + "/api/feedback", {method: "POST", body});
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.error ?? "Could not save feedback.");
}

async function request<T>(
  route: string,
  signal: AbortSignal,
  blob?: Blob,
): Promise<T> {
  const body = blob ? new FormData() : undefined;
  if (blob) body!.append("file", blob, blob instanceof File ? blob.name : "frame.jpg");
  let response: Response;
  try {
    response = await fetch(base + route, {
      method: body ? "POST" : "GET",
      body,
      signal,
    });
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error(errorMessage(0));
  }
  if (!response.ok) {
    if (response.status === 503 && route.startsWith("/api/detect?")) {
      const problem = await response.json().catch(() => null);
      if (typeof problem?.error === "string") throw new Error(problem.error);
    }
    throw new Error(errorMessage(response.status));
  }
  try {
    return (await response.json()) as T;
  } catch {
    throw new Error(
      "The laptop returned an unreadable response. Check the backend and retry.",
    );
  }
}
export async function health(signal: AbortSignal): Promise<Health> {
  if (!mockMode) return request("/api/health", signal);
  if (mockState === "offline") throw new Error(errorMessage(0));
  return {
    ...mockHealth,
    model_loaded: mockState !== "model",
    ollama_model_available: mockState !== "basic",
  };
}
export async function detect(
  blob: Blob,
  signal: AbortSignal,
  scene: Scene,
): Promise<Detected> {
  if (!mockMode) return request("/api/live", signal, blob);
  const result = sample(scene);
  const detections = result.items.map(
    ({ veggie, state, confidence, box_norm, box_px }) => ({
      veggie,
      state,
      confidence,
      box_norm,
      box_px,
    }),
  );
  return { image: result.image, detections, inference_ms: 0 };
}
export async function analyze(
  blob: Blob,
  signal: AbortSignal,
  scene: Scene,
): Promise<Analysis> {
  if (!mockMode) return request("/api/analyze", signal, blob);
  await new Promise<void>((resolve, reject) => {
    const timer = setTimeout(resolve, 700);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("Cancelled", "AbortError"));
      },
      { once: true },
    );
  });
  if (mockState === "error") throw new Error(errorMessage(500));
  const result = sample(scene);
  if (mockState === "basic") result.summary_source = "template";
  return result;
}

let lastPhoneResponse = 0;
export async function phoneHealth(signal: AbortSignal): Promise<{model_loaded: boolean}> {
  if (mockMode) return health(signal);
  try { return {model_loaded: (await combinedHealth(signal)).models_loaded}; }
  catch (error) {
    signal.throwIfAborted();
    // Some servers expose only detect and analyze. A recent inference confirms connectivity.
    if (Date.now() - lastPhoneResponse < 30000) return { model_loaded: true };
    throw error;
  }
}

export type PhoneScene = Scene | "vine";

function demoReport(scene: PhoneScene, size: Size, region: Box = [0, 0, 1, 1]): AnalyzePayload {
  if (scene !== "vine") return normalizeReport(sample(scene), size);
  const regions = [[0.323, 0.349, 0.50, 0.594], [0.51, 0.397, 0.626, 0.535], [0.475, 0.51, 0.58, 0.65]];
  return {
    fruits: regions.map(box => ({
      label: "tomato", conf: 0.94, defects: [],
      box: box.map((v, i) => {
        const axis = i % 2;
        const fraction = (v - region[axis]) / (region[axis + 2] - region[axis]);
        return Math.min(1, Math.max(0, fraction)) * (axis ? size.height : size.width);
      }) as Box,
    })),
    defect_boxes: [],
    verdicts: ["ready", "not_ready", "not_ready"].map((_, i) => ({crop: "tomato", verdict: i === 0 ? "ready" : "not_ready"})),
    counts: [{ crop: "tomato", verdict: "ready", count: 1 }, { crop: "tomato", verdict: "not_ready", count: 2 }],
    summary: "Pick the red tomato. Leave the two green tomatoes on the vine to ripen.",
  };
}

export async function detectFrame(blob: Blob, size: Size, signal: AbortSignal, scene: PhoneScene, region?: Box, thresholds: Thresholds = defaults) {
  signal.throwIfAborted();
  if (mockMode) {
    if (mockState === "offline") throw new Error("Laptop not reachable.");
    return demoReport(scene, size, region).fruits;
  }
  const route = detectRoute("none", thresholds.conf_main, thresholds.check_conf, thresholds.damaged_conf);
  const result = liveRows(await request<BoxDetection[] | OutlineAnalysis>(route, signal, blob), size);
  lastPhoneResponse = Date.now();
  return result;
}

export async function analyzeFrame(blob: Blob, size: Size, signal: AbortSignal, scene: PhoneScene, region?: Box, settings: Settings = defaults) {
  signal.throwIfAborted();
  if (mockMode) {
    await new Promise<void>((resolve, reject) => {
      const abort = () => { clearTimeout(timer); reject(signal.reason); };
      const timer = setTimeout(() => { signal.removeEventListener("abort", abort); resolve(); }, 450);
      signal.addEventListener("abort", abort, { once: true });
    });
    if (mockState === "offline" || mockState === "error") throw new Error("Laptop not reachable. Reconnect to its hotspot and try again.");
    return demoReport(scene, size, region);
  }
  const result = combinedReport(await analyzeOutline(blob, signal, apiOutline[settings.shape], settings.conf_main, settings.check_conf, settings.damaged_conf), size);
  lastPhoneResponse = Date.now();
  return result;
}
