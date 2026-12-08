import { useEffect, useRef } from "react";
import type { ScanRecord } from "../types/api";
import { fruitVerdicts } from "../api/phone";
import { drawOutlines, type DrawingFruit } from "../lib/outlines";
import type { Settings } from "../lib/settings";

function historicalFruit(record: ScanRecord): DrawingFruit[] {
  const statuses = fruitVerdicts(record.report);
  return record.report.fruits.map((fruit, i) => {
    const normalize = (box: typeof fruit.box) => box.map((v, axis) => v / (axis % 2 ? record.size.height : record.size.width)) as typeof box;
    const box = normalize(fruit.box);
    const [l,t,r,b] = box;
    return {id:i+1, crop:fruit.label, status:statuses[i], box, main_conf:fruit.conf,
      ellipse:{cx:(l+r)/2,cy:(t+b)/2,rx:(r-l)/2,ry:(b-t)/2,angle:0},
      linked_defects:fruit.defects.map(d => ({box:normalize(d.box)}))};
  });
}
export function DetectionOverlay({record, settings, updating}: {record: ScanRecord; settings: Settings; updating: boolean}) {
  const canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const element = canvas.current;
    if (!element) return;
    const analysis = record.report.detection;
    const items = analysis?.detections ?? historicalFruit(record);
    function paint() {
      if (!element) return;
      const {width, height} = element.getBoundingClientRect();
      const ctx = element.getContext("2d");
      if (!ctx || !width || !height) return;
      const dpr = Math.min(devicePixelRatio || 1, 3);
      element.width = Math.round(width*dpr); element.height = Math.round(height*dpr);
      ctx.scale(dpr, dpr);
      drawOutlines(ctx, width, height, items, settings, null, analysis?.unlinked_defects);
    }
    const observer = new ResizeObserver(paint); observer.observe(element); paint();
    return () => observer.disconnect();
  }, [record, settings]);
  return <div className="result-photo" aria-busy={updating}><div className="photo-plane"><img src={record.image} alt="Captured scan"/><canvas ref={canvas} aria-hidden="true"/></div>
    {updating && <span role="status" className="scan-update">Updating result…</span>}</div>;
}
