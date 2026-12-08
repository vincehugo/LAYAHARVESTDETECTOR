// @vitest-environment jsdom

import { act, createElement } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import App from "../App";
import { readHistory, saveHistory } from "../lib/history";
import type { ScanRecord } from "../types/api";

const scan: ScanRecord = {
  id: "damaged-scan", created: 10, image: "data:image/jpeg;base64,eA==", size: {width: 100, height: 100},
  report: {
    fruits: [{label: "tomato", status: "damaged", stage: "ripe", conf: 0.9, box: [0, 0, 100, 100], defects: []}],
    defect_boxes: [], summary: "1 tomato looks damaged.",
    counts: [{crop: "tomato", verdict: "damaged", count: 1}],
    verdicts: [{crop: "tomato", verdict: "damaged"}],
  },
};
let root: Root;
let container: HTMLDivElement;

function click(selector: string) {
  const button = container.querySelector<HTMLButtonElement>(selector);
  expect(button, selector).not.toBeNull();
  act(() => button?.click());
}

beforeEach(() => {
  vi.stubGlobal("IS_REACT_ACT_ENVIRONMENT", true);
  vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.spyOn(window, "scrollTo").mockImplementation(() => {});
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue(null);
  Object.defineProperties(HTMLDialogElement.prototype, {
    showModal: {value(this: HTMLDialogElement) { this.open = true; }, configurable: true },
    close: {value(this: HTMLDialogElement) { this.open = false; }, configurable: true },
  });
  const storage = new Map<string, string>();
  vi.stubGlobal("localStorage", {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
  });
  scan.created = Date.now();
  saveHistory(scan);
  container = document.createElement("div");
  document.body.append(container);
  root = createRoot(container);
  act(() => root.render(createElement(App)));
});

afterEach(() => {
  act(() => root?.unmount());
  container?.remove();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

it("cancels result deletion and keeps the current scan", () => {
  click('[aria-label="Result"]');
  click(".photo-actions .field-secondary");
  expect(container.querySelector("dialog[open]")?.textContent).toContain("Delete this photo?");
  expect(document.activeElement?.textContent).toBe("Cancel");
  act(() => container.querySelector("dialog")?.dispatchEvent(new Event("cancel", {cancelable: true})));
  expect(container.querySelector("dialog")).toBeNull();
  expect(container.querySelector("h1")?.textContent).toBe("Scan result");
  expect(readHistory()).toEqual([scan]);
});

it("confirms result deletion, updates today's counts, and restores it with Undo", () => {
  click('[aria-label="Result"]');
  click(".photo-actions .field-secondary");
  click("dialog .field-danger");
  expect(readHistory()).toEqual([]);
  expect(container.querySelector("h1")?.textContent).toBe("Crop scanner");
  expect(container.querySelector(".count-strip > div:last-child strong")?.textContent).toBe("0");
  expect(container.querySelector(".undo-toast [role=status]")?.textContent).toBe("Photo deleted");
  click(".undo-toast button");
  expect(readHistory()).toEqual([scan]);
  expect(container.querySelector(".count-strip > div:last-child strong")?.textContent).toBe("1");
});

it("uses separate confirmation for clearing the entire history", () => {
  click('[aria-label="History"]');
  click(".clear-history");
  expect(container.querySelector("dialog")?.textContent).toContain("Clear all history?");
  click("dialog .field-danger");
  expect(readHistory()).toEqual([]);
});
