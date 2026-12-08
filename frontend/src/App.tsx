import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, BookOpen, Camera, ChevronRight, History, Image as PhotoIcon, Leaf, Layers,
  ScanLine, Sprout, SwitchCamera, Trash2, Wifi, WifiOff } from "lucide-react";
import { analyzeFrame, phoneHealth, mockMode, mockState, type PhoneScene } from "./api/client";
import { mockPhotos } from "./api/mock";
import { farmerSummary, fruitVerdicts } from "./api/phone";
import { useCamera } from "./hooks/useCamera";
import { useBackendStatus } from "./hooks/useBackendStatus";
import { useLiveDetection } from "./hooks/useLiveDetection";
import { captureFrame, viewRegion } from "./lib/frame";
import { cropName, FIELD_IMAGE, FRAME_WIDTH, JPEG_QUALITY, verdictInfo } from "./lib/constants";
import { readHistory, removeHistory, restoreHistory, saveHistory, photoData } from "./lib/history";
import type { Box } from "./types/detection";
import type { ScanRecord, Screen, Verdict } from "./types/api";
import { CameraView } from "./components/CameraView";
import { DetectionOverlay } from "./components/DetectionOverlay";
import { CaptureButton } from "./components/CaptureButton";
import { BottomNav } from "./components/BottomNav";
import { SummaryCard } from "./components/SummaryCard";
import { VerdictBadge } from "./components/VerdictBadge";
import { GlassCard } from "./components/GlassCard";
import { DeletePhotoDialog } from "./components/DeletePhotoDialog";
import { SettingsPanel, SettingsButton } from "./components/SettingsPanel";
import { DetectionDetails } from "./components/DetectionDetails";
import { FruitFeedback } from "./components/FruitFeedback";
import { detectionKey, useSettings } from "./lib/settings";
import { photoError } from "./lib/outlines";
import { usePhotoRefresh } from "./hooks/usePhotoRefresh";
import "./styles/field.css";

const verdicts = Object.keys(verdictInfo) as Verdict[];
const sceneNames: Record<PhoneScene,string> = { vine:"Tomato vine", tomato:"Ripe tomato", chili:"Green chili", mixed:"Mixed harvest",
  damaged_tomato:"Damaged tomato", all_damaged:"All damaged", retake:"Empty frame" };
const titles = { scan: "Crop scanner", result: "Scan result", history: "Scan history", guide: "Field guide" };
const dateLabel = (time: number) => new Date(time).toLocaleString(undefined, {month:"short", day:"numeric", hour:"numeric", minute:"2-digit"});

function Overview({ scans, open }: {scans: ScanRecord[]; open: () => void}) {
  const today = new Date().toDateString();
  const records = scans.filter(scan => new Date(scan.created).toDateString() === today);
  const counts = records.flatMap(scan => scan.report.counts);
  const total = (verdict: Verdict) => counts.filter(entry => entry.verdict === verdict).reduce((sum, entry) => sum + entry.count, 0);
  const check = total("check");
  return <GlassCard className="overview"><div className="card-title"><span className="card-icon"><Sprout/></span><h2>Today's harvest</h2></div>
    <div className="big-count">{String(records.length).padStart(2,"0")}<span>scans today</span></div>
    <div className="count-strip">{(["ready","not_ready","damaged"] as const).map(v => <div key={v}>
      <strong>{total(v)}</strong>
      <span><i className={v}/>{v === "ready" ? "Ready" : verdictInfo[v].label}</span></div>)}</div>
    <p className="check-total">{check} flagged for a damage check</p>
    <button className="text-link" onClick={open}>View scan history <ArrowRight size={16}/></button>
  </GlassCard>;
}
function Guide({ compact, open }: {compact?: boolean; open?: () => void}) {
  return <GlassCard className="guide-card"><div className="card-title"><span className="card-icon"><BookOpen/></span><h2>{compact ? "Quick guide" : "Harvest verdicts"}</h2></div>
    {compact ? <><p>Keep the whole vegetable in frame and hold steady before capturing.</p>
      <button className="text-link" onClick={open}>Open field guide <ArrowRight size={16}/></button></> :
      verdicts.map(v => <div className="guide-row" key={v}><VerdictBadge verdict={v}/><p>{verdictInfo[v].detail}</p></div>)}
  </GlassCard>;
}

export default function App() {
  const [settings, setSettings] = useSettings();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const currentPhoto = useRef<{id: string; blob: Blob} | null>(null);
  const [pendingScan, setPendingScan] = useState<{photo: Omit<ScanRecord, "report">; region?: Box; scene: PhoneScene} | null>(null);
  const [refreshAttempt, setRefreshAttempt] = useState(0);
  const [screen, setScreen] = useState<Screen>("scan");
  const [scene, setScene] = useState<PhoneScene>("vine");
  const [sampleReady, setSampleReady] = useState(false);
  const [facing, setFacing] = useState<"environment"|"user">("environment");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [records, setRecords] = useState<ScanRecord[]>([]);
  const [historyError, setHistoryError] = useState("");
  const [record, setRecord] = useState<ScanRecord | null>(null);
  const [deleteTarget, setDeleteTarget] = useState<ScanRecord | "all" | null>(null);
  const [undo, setUndo] = useState<{removed: ScanRecord[]; message: string; expires: number} | null>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const still = useRef<HTMLImageElement>(null);
  const file = useRef<HTMLInputElement>(null), gallery = useRef<HTMLInputElement>(null);
  const task = useRef<AbortController | null>(null);
  const {value: laptop, retry} = useBackendStatus(phoneHealth);
  const online = laptop?.model_loaded === true;
  const {video, ready, error: cameraError} = useCamera(screen === "scan" && !mockMode && !busy, facing);
  const source = useCallback(() => mockMode ? still.current : video.current, [video]);
  const loop = useLiveDetection(screen === "scan" && !settingsOpen && !busy && (mockMode ? sampleReady : ready), source, scene, settings);
  const sample = mockMode ? (scene === "vine" ? FIELD_IMAGE : mockPhotos[scene]) : null;
  const latest = record ?? records[0];
  const key = detectionKey(settings);
  const updating = screen === "result" && !!latest && latest.detectionKey !== key && !mockMode;
  async function getPhoto(item: Pick<ScanRecord, "id" | "image">) {
    if (currentPhoto.current?.id === item.id) return currentPhoto.current.blob;
    return (await fetch(item.image)).blob();
  }
  function keep(item: ScanRecord) {
    setRecord(item);
    try { setRecords(saveHistory(item)); setHistoryError(""); }
    catch { setHistoryError("This scan could not be saved on this device."); }
  }
  const photoToAnalyze = pendingScan?.photo ?? (updating ? latest : null);
  usePhotoRefresh(photoToAnalyze ? [photoToAnalyze.id, key, refreshAttempt].join(":") : null, async signal => {
    if (!photoToAnalyze) return;
    setError("");
    try {
      const blob = await getPhoto(photoToAnalyze);
      signal.throwIfAborted();
      currentPhoto.current = {id:photoToAnalyze.id, blob};
      const report = await analyzeFrame(blob, photoToAnalyze.size, AbortSignal.any([signal, AbortSignal.timeout(100000)]),
        pendingScan?.scene ?? scene, pendingScan?.region, settings);
      signal.throwIfAborted();
      keep({...photoToAnalyze, report, detectionKey:key});
      if (pendingScan) { retry(); setScreen("result"); window.scrollTo(0,0); }
    } catch (err) {
      if (!signal.aborted) setError(err instanceof Error ? err.message : "Could not analyze this scan.");
    } finally {
      if (!signal.aborted && pendingScan) { setPendingScan(null); setBusy(false); }
    }
  });
  useEffect(() => {
    function refresh() {
      try { setRecords(readHistory()); setHistoryError(""); }
      catch { setHistoryError("Saved scans are unavailable on this device."); }
    }
    refresh();
    window.addEventListener("storage", refresh);
    return () => { window.removeEventListener("storage", refresh); task.current?.abort(); };
  }, []);
  useEffect(() => {
    if (!undo) return;
    const timer = window.setTimeout(() => setUndo(null), Math.max(0, undo.expires - Date.now()));
    return () => window.clearTimeout(timer);
  }, [undo]);
  function go(next: Screen) {
    task.current?.abort(); task.current = null;
    setPendingScan(null); setBusy(false); setError(""); setScreen(next);
    window.scrollTo(0,0);
  }
  function confirmDelete() {
    if (!deleteTarget) return;
    const all = deleteTarget === "all";
    try {
      const { removed, remaining } = removeHistory(all ? undefined : deleteTarget.id);
      setRecords(remaining);
      if (all || currentPhoto.current?.id === deleteTarget.id) currentPhoto.current = null;
      if (all || record?.id === deleteTarget.id) setRecord(null);
      setHistoryError("");
      setUndo({
        removed: !all && !removed.length ? [deleteTarget] : removed,
        message: all ? "History cleared" : "Photo deleted",
        expires: Date.now() + 5000,
      });
      go("scan");
      requestAnimationFrame(() => heading.current?.focus({preventScroll: true}));
    } catch {
      setHistoryError("Could not delete the saved photo. Try again.");
    } finally {
      setDeleteTarget(null);
    }
  }

  function undoDelete() {
    if (!undo || Date.now() >= undo.expires) return;
    try {
      setRecords(restoreHistory(undo.removed));
      setHistoryError("");
      setUndo(null);
      heading.current?.focus({preventScroll: true});
    } catch {
      setHistoryError("Could not restore the deleted photo.");
    }
  }

  async function scan(upload?: File) {
    if (busy || task.current) return;
    const frame = source();
    if (!upload && (!frame || (mockMode ? !sampleReady : !ready))) { file.current?.click(); return; }
    setUndo(null);
    const job = new AbortController(); task.current = job; loop.stop();
    setError("");
    try {
      const region = upload ? undefined : viewRegion(frame!);
      if (upload) {
        const problem = photoError(upload);
        if (problem) throw new Error(problem);
      }
      const pending = upload ?? captureFrame(frame!, FRAME_WIDTH, JPEG_QUALITY, region);
      setBusy(true);
      const blob = await pending;
      const image = await photoData(blob);
      job.signal.throwIfAborted();
      const img = new Image(); img.src = image; await img.decode();
      const size = {width: img.naturalWidth, height: img.naturalHeight};
      job.signal.throwIfAborted();
      const photo = {id: crypto.randomUUID(), created: Date.now(), image, size};
      currentPhoto.current = {id:photo.id, blob};
      setPendingScan({photo, region, scene});
    } catch (failure) {
      if (!job.signal.aborted) {
        setError(failure instanceof Error ? failure.message : "Could not open the photo.");
        setBusy(false);
      }
    } finally { if (task.current === job) task.current = null; }
  }
  const reachable = online || (loop.checked && !loop.problem);
  const status = mockMode && mockState !== "offline" ? "Offline demo" : reachable ? "Offline - connected to laptop" : laptop === undefined ? "Connecting…" : laptop ? "Detector unavailable" : "Not connected";
  const fallback = !mockMode && Boolean(cameraError);
  const instruction = busy ? "Analyzing your photo…" : error || loop.problem ||
    (fallback ? "Camera unavailable. Take or choose a photo." : mockMode && !sampleReady ? "Opening sample…" :
      !mockMode && !ready ? "Opening camera…" : "Center the vegetable and tap capture.");
  function input(kind: "camera" | "gallery") {
    return <input hidden ref={kind === "camera" ? file : gallery} type="file" accept="image/*"
      capture={kind === "camera" ? "environment" : undefined} onChange={e => {
        const chosen = e.target.files?.[0]; e.target.value = ""; if (chosen) void scan(chosen);
      }}/>;
  }
  return <main className={"field-app screen-" + screen}>
    <div className="field-shell"><header className="field-header"><div className="brand-lock"><span className="brand-leaf"><Sprout size={25}/></span>Harvest<span className="brand-light">Lens</span></div>
      <div className="field-header-actions"><button className="connection" onClick={retry} title="Check laptop connection">{reachable || (mockMode && mockState !== "offline") ? <Wifi size={15}/> : <WifiOff size={15}/>} {status}</button><SettingsButton open={() => setSettingsOpen(true)}/></div></header>
    <div className="page-heading"><div>
      <h1 ref={heading} tabIndex={-1}>{titles[screen]}</h1>{screen === "scan" && <p>Check the harvest readiness of your vegetables.</p>}</div>
      <span className="field-date">{new Date().toLocaleDateString(undefined,{weekday:"long",month:"short",day:"numeric"})}</span>
    </div>
    {screen === "scan" && <div className="scan-layout">
      <CameraView key={mockMode ? scene : "camera"} video={video} still={still} sample={sample} ready={ready} onLoad={() => setSampleReady(true)}
        chip={loop.labels.join(" · ") || (loop.checked && !loop.problem ? "No vegetable found" : "")}>
        <div className="capture-area"><p className="capture-hint" role={error ? "alert" : "status"}>{instruction}</p>
        <div className="capture-tools"><button className="round-tool" aria-label="Choose from gallery" disabled={busy} onClick={() => gallery.current?.click()}><PhotoIcon/></button>
          <CaptureButton onClick={() => void scan()} busy={busy} label={fallback ? "Take or choose photo" : "Capture scan"}/>
          {mockMode ? <label className="round-tool scene-select" title="Choose sample scene"><SwitchCamera aria-hidden="true"/>
            <select aria-label="Choose sample scene" value={scene} onChange={e => { setSampleReady(false); setScene(e.target.value as PhoneScene); setError(""); }}>
            {Object.entries(sceneNames).map(([value,title]) => <option key={value} value={value}>{title}</option>)}</select></label> :
            <button className="round-tool" aria-label={fallback ? "Scan guide" : "Switch camera"} onClick={() => fallback ? go("guide") : setFacing(facing === "user" ? "environment" : "user")}>{fallback ? <BookOpen/> : <SwitchCamera/>}</button>}
        </div></div>{input("camera")}{input("gallery")}
      </CameraView>
      <aside className="scan-aside"><Overview scans={records} open={() => go("history")}/><Guide compact open={() => go("guide")}/>
        {historyError && <p className="message" role="alert">{historyError}</p>}</aside>
    </div>}
    {screen === "result" && (latest ? <div className="result-layout"><DetectionOverlay record={latest} settings={settings} updating={updating && !error}/>
      <div className="card-stack flex flex-col gap-4"><SummaryCard text={farmerSummary(latest.report)}/><GlassCard><div className="card-title"><span className="card-icon"><ScanLine/></span><h2>Harvest verdict</h2></div>
      {latest.report.fruits.length ? fruitVerdicts(latest.report).map((v,i) => <div className="fruit-row" key={i}>
        <span>{latest.report.detection?.detections[i]?.id ?? i+1}. {cropName(latest.report.fruits[i].label)}</span><VerdictBadge verdict={v}/>
        <FruitFeedback key={latest.id + ":" + (latest.detectionKey ?? "")} id={latest.report.detection?.detections[i]?.id ?? i+1}
          analysis={latest.report.detection} getPhoto={() => getPhoto(latest)}/></div>) :
        <div className="guide-row"><VerdictBadge verdict="retake"/></div>}</GlassCard>
      <GlassCard><DetectionDetails report={latest.report}/></GlassCard>
      {error && <div role="alert">{error} <button onClick={() => {setError(""); setRefreshAttempt(n => n+1);}}>Retry update</button></div>}
      {historyError && <p className="message" role="alert">{historyError}</p>}
      <div className="photo-actions">
        <button className="field-primary" onClick={() => go("scan")}><Camera size={20}/>Scan again</button>
        <button className="field-secondary" onClick={() => setDeleteTarget(latest)}><Trash2 size={19}/>Delete photo</button>
      </div></div></div> :
      <GlassCard className="empty-panel"><Layers/><h2>No scan yet</h2><p>Capture a vegetable to see its harvest verdict.</p><button className="field-primary" onClick={() => go("scan")}>Open scanner <ArrowRight/></button></GlassCard>)}
    {screen === "history" && <div className="history-layout"><GlassCard><div className="card-title"><span className="card-icon"><History/></span><h2>Saved scans</h2><span className="small-total">{records.length}</span></div>
      {historyError && <p className="message" role="alert">{historyError}</p>}
      {records.length ? <>
        {records.map(row => <div className="history-entry" key={row.id}>
          <button className="history-row" onClick={() => {setRecord(row);go("result");}}>
            <img src={row.image} alt=""/><span><strong>{[...new Set(row.report.fruits.map(f => cropName(f.label)))].join(", ") || "No fruit found"}</strong>
            <small>{dateLabel(row.created)}</small></span><span className="circle-chev"><ChevronRight size={18}/></span>
          </button>
          <button className="round-tool" aria-label={`Delete photo from ${dateLabel(row.created)}`} title="Delete photo" onClick={() => setDeleteTarget(row)}><Trash2 size={19}/></button>
        </div>)}
        <button className="field-secondary clear-history" onClick={() => setDeleteTarget("all")}><Trash2 size={19}/>Clear all history</button>
      </> :
        <div className="empty-content"><p>No scans saved yet. Your next scan will appear here.</p><button className="text-link" onClick={() => go("scan")}>Open scanner <ArrowRight size={16}/></button></div>}
    </GlassCard></div>}
    {screen === "guide" && <div className="history-layout"><Guide/><GlassCard><div className="card-title"><Leaf/><h2>Taking a scan</h2></div>
      <p>Use even light. Keep the fruit in focus and include its edges. Tap the shutter or choose a photo from your gallery.</p>
      <button className="text-link" onClick={() => go("scan")}>Open scanner <ArrowRight size={16}/></button></GlassCard></div>}
    </div><BottomNav screen={screen} go={go} settings={() => setSettingsOpen(true)}/>
    {settingsOpen && <SettingsPanel settings={settings} change={setSettings} close={() => setSettingsOpen(false)} sam={latest?.report.detection?.sam_available}/>}
    {deleteTarget && <DeletePhotoDialog all={deleteTarget === "all"} onCancel={() => setDeleteTarget(null)} onConfirm={confirmDelete}/>}
    {undo && <aside className="undo-toast" aria-label="Undo deletion">
      <span role="status">{undo.message}</span><button onClick={undoDelete}>Undo</button>
    </aside>}
  </main>;
}

