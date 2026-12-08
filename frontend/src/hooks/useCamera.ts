import { useEffect, useRef, useState } from "react";
export function useCamera(enabled: boolean, facing: "user" | "environment" = "environment") {
  const video = useRef<HTMLVideoElement>(null);
  const [ready, setReady] = useState(false),
    [error, setError] = useState("");
  useEffect(() => {
    let epoch = 0,
      stream: MediaStream | undefined;
    const element = video.current;
    function stop() {
      epoch++;
      stream?.getTracks().forEach((track) => track.stop());
      stream = undefined;
      if (element) element.srcObject = null;
      setReady(false);
    }
    async function sync() {
      stop();
      setError("");
      if (!enabled || document.hidden || !element) return;
      const id = epoch;
      try {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("secure");
        const next = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            facingMode: { ideal: facing },
            width: { ideal: 1280 },
            height: { ideal: 720 },
          },
        });
        if (id !== epoch) {
          next.getTracks().forEach((t) => t.stop());
          return;
        }
        stream = next;
        element.srcObject = next;
        await element.play();
        if (id === epoch) setReady(true);
      } catch (reason) {
        if (id !== epoch) return;
        stop();
        const denied =
          reason instanceof DOMException && reason.name === "NotAllowedError";
        setError(
          denied
            ? "Allow camera access in your browser settings, or choose a photo."
            : !navigator.mediaDevices
              ? "Open this page over HTTPS to use the camera, or choose a photo."
              : "Check that your camera is available, or choose a photo.",
        );
      }
    }
    void sync();
    document.addEventListener("visibilitychange", sync);
    return () => {
      stop();
      document.removeEventListener("visibilitychange", sync);
    };
  }, [enabled, facing]);
  return { video, ready, error };
}
