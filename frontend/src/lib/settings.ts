import { useEffect, useState } from "react";
import type { OutlineMode } from "../types/outline";

export const presets = {
  Balanced: {conf_main: .40, check_conf: .35, damaged_conf: .75},
  "Catch more damage": {conf_main: .40, check_conf: .25, damaged_conf: .55},
  "Fewer false alarms": {conf_main: .45, check_conf: .50, damaged_conf: .85},
};
export type Thresholds = typeof presets.Balanced;
export type Preset = keyof typeof presets;
export interface Settings extends Thresholds {
  preset: Preset | "Custom";
  shape: OutlineMode;
  labels: boolean;
  fill: boolean;
  spots: boolean;
  confidence: boolean;
}
export const defaults: Settings = {...presets.Balanced, preset: "Balanced", shape: "ellipse",
  labels: true, fill: false, spots: true, confidence: false};
const key = "harvest-lens.settings.v1";
export const ranges = {conf_main: [.20, .80], check_conf: [.20, .80], damaged_conf: [.40, .95]} as const;

export function applyPreset(settings: Settings, preset: Preset): Settings {
  return {...settings, ...presets[preset], preset};
}
export function changeThreshold(settings: Settings, field: keyof Thresholds, value: number): Settings {
  const [min, max] = ranges[field];
  const next = {...settings, [field]: Math.min(max, Math.max(min, value)), preset: "Custom" as const};
  if (field === "damaged_conf") next.check_conf = Math.min(next.check_conf, +(next.damaged_conf - .05).toFixed(2));
  else next.damaged_conf = Math.max(next.damaged_conf, +(next.check_conf + .05).toFixed(2));
  return next;
}
export function loadSettings(): Settings {
  try {
    const s = JSON.parse(localStorage.getItem(key) ?? "null");
    if (!s || !["box", "ellipse", "polygon"].includes(s.shape) ||
      !["labels","fill","spots","confidence"].every(k => typeof s[k] === "boolean") ||
      !Object.entries(ranges).every(([k,[min,max]]) => typeof s[k] === "number" && s[k] >= min && s[k] <= max) ||
      s.damaged_conf < +(s.check_conf + .05).toFixed(2)) return defaults;
    const preset = Object.hasOwn(presets, s.preset) && Object.entries(presets[s.preset as Preset]).every(([k,v]) => s[k] === v)
      ? s.preset : "Custom";
    return {...s, preset};
  } catch { return defaults; }
}
export function saveSettings(settings: Settings) {
  try { localStorage.setItem(key, JSON.stringify(settings)); } catch { /* Keep the current session usable. */ }
}
export function useSettings() {
  const [settings, setSettings] = useState(loadSettings);
  useEffect(() => saveSettings(settings), [settings]);
  return [settings, setSettings] as const;
}
export function detectionKey(s: Settings) {
  return [s.conf_main, s.check_conf, s.damaged_conf, s.shape === "polygon"].join("/");
}
