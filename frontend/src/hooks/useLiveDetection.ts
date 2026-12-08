import { useEffect, useRef, useState } from "react";
import { detectFrame, type PhoneScene } from "../api/client";
import { captureFrame, viewRegion, type FrameSource } from "../lib/frame";
import { FRAME_WIDTH, JPEG_QUALITY, cropName } from "../lib/constants";

import type { Thresholds } from "../lib/settings";

export function useLiveDetection(enabled: boolean, source: () => FrameSource | null, scene: PhoneScene, thresholds: Thresholds) {
  const {conf_main, check_conf, damaged_conf} = thresholds;
  const [labels, setLabels] = useState<string[]>([]);
  const [problem, setProblem] = useState("");
  const [checked, setChecked] = useState(false);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => {
    const task = new AbortController();
    pending.current = task;
    let timer: ReturnType<typeof setTimeout>;
    setLabels([]); setChecked(false); setProblem("");
    async function poll() {
      let delay = 850;
      try {
        const frame = source();
        if (frame && !document.hidden) {
          const width = frame instanceof HTMLVideoElement ? frame.videoWidth : frame.naturalWidth;
          const height = frame instanceof HTMLVideoElement ? frame.videoHeight : frame.naturalHeight;
          const region = viewRegion(frame);
          const w = width * (region[2] - region[0]), h = height * (region[3] - region[1]);
          const ratio = Math.min(1, FRAME_WIDTH / Math.max(w, h));
          const blob = await captureFrame(frame, FRAME_WIDTH, JPEG_QUALITY, region);
          const rows = await detectFrame(blob, {width: Math.round(w * ratio), height: Math.round(h * ratio)},
            AbortSignal.any([task.signal, AbortSignal.timeout(12000)]), scene, region, {conf_main, check_conf, damaged_conf});
          if (!task.signal.aborted) {
            setLabels([...new Set(rows.map(row => cropName(row.label)))]);
            setProblem(""); setChecked(true);
          }
        }
      } catch {
        if (!task.signal.aborted) { setLabels([]); setProblem("Laptop not reachable"); }
        delay = 3000;
      }
      if (!task.signal.aborted) timer = setTimeout(poll, delay);
    }
    if (enabled) void poll();
    return () => { task.abort(); clearTimeout(timer); };
  }, [enabled, source, scene, conf_main, check_conf, damaged_conf]);
  return { labels, checked, problem, stop: () => pending.current?.abort() };
}

