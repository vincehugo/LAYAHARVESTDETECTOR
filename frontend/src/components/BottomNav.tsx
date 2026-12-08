import { ScanLine, Layers, History, BookOpen } from "lucide-react";
import { SettingsButton } from "./SettingsPanel";
import type { Screen } from "../types/api";
const entries = [
  { screen: "scan", label: "Scan", Icon: ScanLine }, { screen: "result", label: "Result", Icon: Layers },
  { screen: "history", label: "History", Icon: History }, { screen: "guide", label: "Field guide", Icon: BookOpen },
] as const;
export function BottomNav({ screen, go, settings }: {screen: Screen; go: (screen: Screen) => void; settings: () => void}) {
  return <nav className="field-nav" aria-label="Main navigation">{entries.map(({screen: tab, label, Icon}) =>
    <button key={tab} aria-label={label} aria-current={screen === tab ? "page" : undefined} title={label}
      onClick={() => go(tab)}><Icon size={21} aria-hidden="true"/>{screen === tab && <span>{label}</span>}</button>)}<SettingsButton open={settings}/></nav>;
}

