import { HISTORY_KEY } from "./constants";
import type { ScanRecord } from "../types/api";

function isScan(value: unknown): value is ScanRecord {
  if (!value || typeof value !== "object") return false;
  const scan = value as Partial<ScanRecord>;
  return typeof scan.id === "string" && typeof scan.created === "number" &&
    typeof scan.image === "string" && /^data:image\/(?:jpeg|png|webp);base64,/.test(scan.image) &&
    Boolean(scan.size?.width && scan.size.height && scan.report && Array.isArray(scan.report.fruits) &&
    Array.isArray(scan.report.verdicts) && Array.isArray(scan.report.counts) && Array.isArray(scan.report.defect_boxes));
}

export function readHistory(): ScanRecord[] {
  const data: unknown = JSON.parse(localStorage.getItem(HISTORY_KEY) ?? "[]");
  if (!Array.isArray(data) || !data.every(isScan)) throw new Error("Saved scans could not be read on this device.");
  return data;
}
export function saveHistory(scan: ScanRecord) {
  const rows = [scan, ...readHistory().filter(row => row.id !== scan.id)].slice(0, 20);
  while (rows.length) {
    try { localStorage.setItem(HISTORY_KEY, JSON.stringify(rows)); return rows; }
    catch (err) {
      if (!(err instanceof DOMException) || err.name !== "QuotaExceededError" || rows.length === 1) throw err;
      rows.pop();
    }
  }
  return rows;
}

export function removeHistory(id?: string) {
  const records = readHistory();
  const removed = id ? records.filter(record => record.id === id) : records;
  const remaining = id ? records.filter(record => record.id !== id) : [];
  localStorage.setItem(HISTORY_KEY, JSON.stringify(remaining));
  return { removed, remaining };
}

export function restoreHistory(removed: ScanRecord[]) {
  const records = readHistory();
  const ids = new Set(records.map(record => record.id));
  const restored = [...records, ...removed.filter(record => !ids.has(record.id))]
    .sort((first, second) => second.created - first.created).slice(0, 20);
  localStorage.setItem(HISTORY_KEY, JSON.stringify(restored));
  return restored;
}

export function photoData(blob: Blob): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result));
    reader.onerror = () => reject(new Error("Could not read this photo."));
    reader.readAsDataURL(blob);
  });
}

