import { Check, Clock3, RotateCcw, Search, TriangleAlert } from "lucide-react";
import type { Verdict } from "../types/api";
import { verdictInfo } from "../lib/constants";
export const verdictIcons = { ready: Check, not_ready: Clock3, check: Search, damaged: TriangleAlert, retake: RotateCcw };
export function VerdictBadge({ verdict }: { verdict: Verdict }) {
  const Icon = verdictIcons[verdict];
  return <span className={"verdict-badge " + verdict}><Icon size={17} aria-hidden="true" />{verdictInfo[verdict].label}</span>;
}

