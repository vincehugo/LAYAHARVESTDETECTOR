import { useEffect, useRef } from "react";

// The cleanup cancels both a pending timer and a request that already started.
export function debounceDetection(run: (signal: AbortSignal) => void, delay = 300) {
  const job = new AbortController();
  const timer = setTimeout(() => run(job.signal), delay);
  return () => { clearTimeout(timer); job.abort(); };
}

export function usePhotoRefresh(key: string | null, run: (signal: AbortSignal) => Promise<void>) {
  const callback = useRef(run);
  useEffect(() => { callback.current = run; });
  useEffect(() => {
    if (key !== null) return debounceDetection(signal => void callback.current(signal));
  }, [key]);
}
