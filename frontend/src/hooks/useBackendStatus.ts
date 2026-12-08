import { useEffect, useState } from "react";
export function useBackendStatus<T>(checkHealth: (signal: AbortSignal) => Promise<T>) {
  const [value, setValue] = useState<T | null | undefined>(undefined);
  const [attempt, retry] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      try {
        const next = await checkHealth(
          AbortSignal.any([controller.signal, AbortSignal.timeout(5000)]),
        );
        if (!controller.signal.aborted) setValue(next);
      } catch {
        if (!controller.signal.aborted) setValue(null);
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 10000);
    }
    void poll();
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [attempt, checkHealth]);
  return { value, retry: () => retry((n) => n + 1) };
}
