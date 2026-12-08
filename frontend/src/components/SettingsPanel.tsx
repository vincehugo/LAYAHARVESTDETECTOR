import { useEffect, useRef } from "react";
import { RotateCcw, Settings as Gear, X } from "lucide-react";
import { applyPreset, changeThreshold, defaults, presets, ranges, type Preset, type Settings, type Thresholds } from "../lib/settings";
import "../styles/settings.css";

const sliders: [keyof Thresholds, string, string][] = [
  ["conf_main", "Fruit detection confidence", "Raise this to hide less certain fruit detections."],
  ["check_conf", "Check for damage", "Lower this to flag more spots for a closer look."],
  ["damaged_conf", "Damaged", "Higher means fewer false alarms but may miss real damage."],
];

export function SettingsButton({open}: {open: () => void}) {
  return <button className="settings-button" aria-label="Settings" title="Settings" aria-haspopup="dialog" onClick={open}><Gear size={21}/></button>;
}
export function SettingsPanel({settings, change, close, sam}: {
  settings: Settings; change: (value: Settings) => void; close: () => void; sam?: boolean;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const first = useRef<HTMLButtonElement>(null);
  const last = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    const element = dialog.current!;
    element.showModal();
    first.current?.focus();
    return () => element.close();
  }, []);
  return <dialog ref={dialog} aria-labelledby="settings-title" aria-modal="true" className="settings-panel"
    onCancel={e => {e.preventDefault(); close();}} onKeyDown={e => {
      if (e.key !== "Tab") return;
      if (e.shiftKey && document.activeElement === first.current) {e.preventDefault(); last.current?.focus();}
      if (!e.shiftKey && document.activeElement === last.current) {e.preventDefault(); first.current?.focus();}
    }}>
    <header><h2 id="settings-title">Settings</h2><button ref={first} aria-label="Close settings" onClick={close}><X/></button></header>
    <fieldset><legend>Detection</legend>
      <label className="setting-select">Preset<select value={settings.preset} onChange={e => change(applyPreset(settings, e.target.value as Preset))}>
        {Object.keys(presets).map(p => <option key={p}>{p}</option>)}{settings.preset === "Custom" && <option disabled>Custom</option>}
      </select></label>
      {sliders.map(([field, title, hint]) => <div key={field} className="setting-slider">
        <label htmlFor={field}>{title}<output htmlFor={field}>{settings[field].toFixed(2)}</output></label>
        <input type="range" id={field} min={ranges[field][0]} max={ranges[field][1]} step=".01" value={settings[field]}
          aria-describedby={field + "-hint"} onChange={e => change(changeThreshold(settings, field, e.target.valueAsNumber))}/>
        <small id={field + "-hint"}>{hint}</small></div>)}
    </fieldset><fieldset><legend>Photo overlay</legend>
      <label className="setting-select">Shape<select value={settings.shape} onChange={e => change({...settings,shape:e.target.value as Settings["shape"]})}>
        <option value="box">Box</option><option value="ellipse">Ellipse</option><option value="polygon">Polygon</option>
      </select></label>
      {settings.shape === "polygon" && sam !== true && <small>{sam === false ? "MobileSAM is unavailable. Showing ellipses." : "Polygons use MobileSAM when available. Otherwise, fruit appear as ellipses."}</small>}
      {([["labels","Show labels"],["fill","Fill"],["spots","Show damage spots"],["confidence","Show confidence numbers"]] as const).map(([field,label]) =>
        <label key={field} className="setting-toggle">{label}<input type="checkbox" checked={settings[field]} onChange={e => change({...settings,[field]:e.target.checked})}/></label>)}
    </fieldset>
    <p>Feedback stays on the computer running HarvestLens. Each correction saves the photo and its detections there.</p>
    <button ref={last} className="settings-reset" onClick={() => change({...defaults})}><RotateCcw size={16}/>Reset to defaults</button>
  </dialog>;
}
