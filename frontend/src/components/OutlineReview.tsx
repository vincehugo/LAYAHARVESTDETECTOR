import { useEffect, useRef, useState } from "react";
import { analyzeOutline, combinedHealth } from "../api/client";
import { combinedReport, farmerSummary } from "../api/phone";
import { useBackendStatus } from "../hooks/useBackendStatus";
import { useCamera } from "../hooks/useCamera";
import { captureFrame } from "../lib/frame";
import { apiOutline, cropNames, crops, drawOutlines, outlineStatus, photoError, photoTypes } from "../lib/outlines";
import type { OutlineAnalysis } from "../types/outline";
import { Icon } from "./Icon";
import "../styles/outlines.css";

import { SettingsPanel, SettingsButton } from "./SettingsPanel";
import { useSettings, detectionKey } from "../lib/settings";
import { usePhotoRefresh } from "../hooks/usePhotoRefresh";
import { FruitFeedback } from "./FruitFeedback";
import { DetectionDetails } from "./DetectionDetails";

export function OutlineReview() {
  const [photo, setPhoto] = useState<{ file: File; url: string } | null>(null);
  const [analysis, setAnalysis] = useState<OutlineAnalysis | null>(null);
  const [settings, setSettings] = useSettings();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [attempt, setAttempt] = useState(0);
  const mode = settings.shape;
  const [selected, select] = useState<number | null>(null);
  const [waiting, setWaiting] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState("");
  const [cameraOpen, setCameraOpen] = useState(false);
  const { video, ready: cameraReady, error: cameraError } = useCamera(cameraOpen);
  const { value: backend } = useBackendStatus(combinedHealth);
  const image = useRef<HTMLImageElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const preview = useRef<HTMLDivElement>(null);
  useEffect(() => () => {
    if (photo) URL.revokeObjectURL(photo.url);
  }, [photo]);

  usePhotoRefresh(photo && photo.url + detectionKey(settings) + attempt, async signal => {
    if (!photo) return;
    setWaiting(true); setError("");
    try {
      const value = await analyzeOutline(photo.file, AbortSignal.any([signal, AbortSignal.timeout(100000)]),
        apiOutline[mode], settings.conf_main, settings.check_conf, settings.damaged_conf);
      if (!signal.aborted) setAnalysis(value);
    } catch (err) {
      if (!signal.aborted) setError(err instanceof Error ? err.message : "Could not analyze this photo.");
    } finally { if (!signal.aborted) setWaiting(false); }
  });

  function choose(file?: File) {
    if (!file) return;
    const problem = photoError(file);
    if (problem) {
      setError(problem);
      return;
    }
    setPhoto({ file, url: URL.createObjectURL(file) });
    setCameraOpen(false);
    setAnalysis(null); select(null); setError(""); setWaiting(true);
  }

  async function capture() {
    if (!video.current) return;
    try {
      const blob = await captureFrame(video.current, 2000, 0.9);
      choose(new File([blob], "Webcam photo.jpg", { type: "image/jpeg" }));
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : "Could not capture a frame.");
    }
  }

  useEffect(() => {
    const img = image.current;
    const overlay = canvas.current;
    const area = preview.current;
    const context = overlay?.getContext("2d");
    if (!img || !overlay || !area || !context) return;
    function paint() {
      if (!img || !overlay || !area || !context) return;
      const rect = img.getBoundingClientRect();
      const origin = area.getBoundingClientRect();
      if (!rect.width || !rect.height) return;
      const dpr = window.devicePixelRatio || 1;
      overlay.style.left = `${rect.left - origin.left}px`;
      overlay.style.top = `${rect.top - origin.top}px`;
      overlay.style.width = `${rect.width}px`;
      overlay.style.height = `${rect.height}px`;
      overlay.width = Math.max(1, Math.round(rect.width * dpr));
      overlay.height = Math.max(1, Math.round(rect.height * dpr));
      context.setTransform(overlay.width / rect.width, 0, 0, overlay.height / rect.height, 0, 0);
      drawOutlines(context, rect.width, rect.height, analysis?.detections ?? [], settings, selected, analysis?.unlinked_defects);
    }
    const observer = new ResizeObserver(paint);
    observer.observe(img);
    observer.observe(area);
    img.addEventListener("load", paint);
    window.addEventListener("resize", paint);
    paint();
    return () => {
      observer.disconnect();
      img.removeEventListener("load", paint);
      window.removeEventListener("resize", paint);
    };
  }, [photo, analysis, settings, selected, cameraOpen]);

  const detections = analysis?.detections ?? [];
  const ready = analysis ? crops.reduce((total, crop) => total + analysis.summary[crop].ready_to_harvest, 0) : 0;
  const report = analysis ? combinedReport(analysis, analysis.image) : null;

  return (
    <main className="app outline-review">
      <header className="mast">
        <div className="brand"><span className="brandmark"><Icon name="mark" size={26} /></span>Harvest Lens</div>
        <div className="field-header-actions"><a className="review-link" href="?view=camera">Live camera</a><SettingsButton open={() => setSettingsOpen(true)}/></div>
      </header>
      <div className="outline-heading">
        <h1>Photo review</h1>
        <div className="outline-upload">
          <label><span className="outline-upload-button">Choose a photo</span>
            <input className="sr-only" type="file" accept={photoTypes.join(",")} onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              choose(file);
            }} />
          </label>
          <button type="button" className="outline-action" aria-expanded={cameraOpen}
            onClick={() => setCameraOpen(!cameraOpen)}>{cameraOpen ? "Close webcam" : "Use webcam"}</button>
          {photo && <span className="outline-filename" title={photo.file.name}>{photo.file.name}</span>}
        </div>
      </div>
      {backend === null && <p className="outline-banner" role="status">
        <Icon name="warning" size={19} /> Backend offline. Start the server to analyze photos.
      </p>}
      {backend?.models_loaded === false && <p className="outline-banner" role="status">
        <Icon name="warning" size={19} /> Detector unavailable. Check both model checkpoints on the backend.
      </p>}
      <div className="outline-workspace">
        <section aria-label="Annotated photo" aria-busy={waiting}>
          <div className="outline-preview" ref={preview} data-dragging={dragging}
            onDragOver={(event) => {
              if (event.dataTransfer.types.includes("Files")) {
                event.preventDefault();
                setDragging(true);
              }
            }}
            onDragLeave={(event) => {
              if (!(event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget))) setDragging(false);
            }}
            onDrop={(event) => {
              event.preventDefault();
              setDragging(false);
              choose(event.dataTransfer.files[0]);
            }}>
            {cameraOpen ? <video ref={video} autoPlay muted playsInline aria-label="Webcam preview" /> :
              photo ? <><img ref={image} src={photo.url} alt="Submitted photo" /><canvas ref={canvas} aria-hidden="true" /></> :
              <div className="outline-empty"><Icon name="gallery" size={32} /><p>Drop a photo here</p><span>JPEG, PNG or WebP · up to 10 MB</span></div>}
          </div>
          {cameraOpen && <div className="outline-camera-actions">
            <button type="button" className="outline-action" disabled={!cameraReady} onClick={() => void capture()}>Take photo</button>
            {cameraError && <p className="outline-error" role="alert">{cameraError}</p>}
          </div>}
          <p className="outline-status" role="status">
            {waiting ? "Analyzing photo…" :
              mode === "polygon" && analysis?.sam_available === false ? "MobileSAM is unavailable. Showing ellipses." :
              mode === "polygon" && analysis?.sam_fallbacks ? `${analysis.sam_fallbacks} fruit detections use ellipse fallback.` : ""}
          </p>
          {error && <p className="outline-error" role="alert">{error}</p>}
          {photo && <button type="button" className="outline-action" disabled={waiting || cameraOpen}
            onClick={() => setAttempt(n => n + 1)}><Icon name="refresh" size={16}/> Run again</button>}
        </section>
        <aside aria-label="Harvest results">
          <div className="outline-results-heading">
            <h2>Harvest results</h2>
            {analysis && <span>{Math.round(analysis.timing_ms)} ms</span>}
          </div>
          {analysis ? <>
            <p className="outline-ready"><Icon name="check" size={19} /> <strong>{ready} ready to harvest</strong></p>
            {crops.map((crop) => {
              const counts = analysis.summary[crop];
              return <div className="outline-count" key={crop}>
                <strong>{cropNames[crop]}</strong>
                <span>{counts.unripe} unripe · {counts.half} half · {counts.ripe} ripe</span>
                <span>{counts.ready} ready · {counts.not_ready} not ready</span>
                <span>{counts.check} check for damage · {counts.damaged} damaged</span>
              </div>;
            })}
            {report && <><h3>Farmer summary</h3><p>{farmerSummary(report)}</p><DetectionDetails report={report}/></>}
            {detections.length === 0 ? <p>No fruit found. Try a closer, brighter photo.</p> : <>
              <h3>Detected items</h3>
              <div className="outline-items">
                {detections.map((item) => (
                  <div key={item.id} className="outline-fruit-row"><button type="button" aria-pressed={selected === item.id}
                    onClick={() => select(selected === item.id ? null : item.id)}>
                    <span>{item.id}. {item.crop && cropNames[item.crop]}</span>
                    <span className="outline-item-state">{outlineStatus(item)}</span>
                  </button><FruitFeedback key={photo?.url + ':' + JSON.stringify(analysis.thresholds)} id={item.id} analysis={analysis} getPhoto={async () => photo!.file}/></div>
                ))}
              </div>
            </>}
          </> : <p>{waiting ? "Checking the photo…" : "Results appear after a photo is analyzed."}</p>}
        </aside>
      </div>
      {settingsOpen && <SettingsPanel settings={settings} change={setSettings} close={() => setSettingsOpen(false)} sam={analysis?.sam_available}/>}
    </main>
  );
}
