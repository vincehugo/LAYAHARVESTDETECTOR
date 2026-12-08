import { Sprout } from "lucide-react";
import { GlassCard } from "./GlassCard";
export function SummaryCard({ text, note }: {text: string; note?: string}) {
  return <GlassCard><div className="card-title"><Sprout /><h2>Farmer summary</h2></div>
    <p className="summary-copy">{text}</p>{note && <p className="damage-note">{note}</p>}</GlassCard>;
}

