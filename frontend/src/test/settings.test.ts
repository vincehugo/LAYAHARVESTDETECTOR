import { afterEach, expect, it, vi } from "vitest";
import { applyPreset, changeThreshold, defaults, loadSettings, presets, saveSettings, type Preset } from "../lib/settings";
import { debounceDetection } from "../hooks/usePhotoRefresh";

afterEach(() => {vi.unstubAllGlobals(); vi.useRealTimers();});
it.each(Object.keys(presets) as Preset[])("applies all three thresholds for %s", preset => {
  expect(applyPreset(defaults,preset)).toMatchObject({...presets[preset], preset});
});
it("marks edits custom and keeps a five-point gap in both directions", () => {
  const high = changeThreshold(defaults,"check_conf",.80);
  expect(high).toMatchObject({preset:"Custom",check_conf:.80,damaged_conf:.85});
  expect(changeThreshold(high,"damaged_conf",.40)).toMatchObject({damaged_conf:.40,check_conf:.35});
  expect(changeThreshold(defaults,"conf_main",.40).preset).toBe("Custom");
});
it("round trips all settings and recovers from empty or malformed storage", () => {
  let value: string | null = null;
  vi.stubGlobal("localStorage",{getItem:() => value,setItem:(_:string,v:string) => {value=v;}});
  expect(loadSettings()).toEqual(defaults);
  const settings = {...changeThreshold(defaults,"conf_main",.55), shape:"polygon" as const, fill:true, labels:false, spots:false,confidence:true};
  saveSettings(settings);
  expect(loadSettings()).toEqual(settings);
  value = "{";
  expect(loadSettings()).toEqual(defaults);
});
it("works with storage blocked", () => {
  const blocked = () => {throw new Error("Storage blocked");};
  vi.stubGlobal("localStorage",{getItem:blocked,setItem:blocked});
  expect(loadSettings()).toEqual(defaults);
  expect(() => saveSettings(defaults)).not.toThrow();
});
it("coalesces rapid changes and aborts the active detection when replaced", () => {
  vi.useFakeTimers();
  const run = vi.fn<(signal:AbortSignal) => void>();
  const cancel = debounceDetection(run);
  vi.advanceTimersByTime(250); cancel();
  const abort = debounceDetection(run);
  vi.advanceTimersByTime(299);
  expect(run).not.toHaveBeenCalled();
  vi.advanceTimersByTime(1);
  expect(run).toHaveBeenCalledTimes(1);
  const signal = run.mock.calls[0][0];
  expect(signal.aborted).toBe(false);
  abort();
  expect(signal.aborted).toBe(true);
});
