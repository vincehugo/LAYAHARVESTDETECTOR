import { useEffect, useId, useState } from "react";
import { submitFeedback } from "../api/client";
import type { OutlineAnalysis } from "../types/outline";

export function FruitFeedback({id, analysis, getPhoto}: {id: number; analysis?: OutlineAnalysis; getPhoto: () => Promise<Blob>}) {
  const [open, setOpen] = useState(false);
  const [choice, setChoice] = useState("");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [saved, setSaved] = useState(false);
  const form = useId();
  useEffect(() => {
    if (saved) { const timer = setTimeout(() => setSaved(false), 4000); return () => clearTimeout(timer); }
  }, [saved]);
  async function submit() {
    if (!analysis || !choice || saving) return;
    setSaving(true); setError("");
    try {
      await submitFeedback(await getPhoto(), analysis, id, choice);
      setOpen(false); setSaved(true); setChoice("");
    } catch (err) { setError(err instanceof Error ? err.message : "Could not save feedback. Try again."); }
    finally { setSaving(false); }
  }
  return <div className="fruit-feedback"><button type="button" className="wrong-button" aria-expanded={open} aria-controls={form}
    onClick={() => setOpen(!open)}>Wrong?</button>
    {open && <form id={form} className="correction-form" onSubmit={e => {e.preventDefault(); void submit();}}>
      {analysis ? <><select aria-label={"Correction for fruit " + id} value={choice} required disabled={saving} onChange={e => setChoice(e.target.value)}>
        <option value="" disabled>Choose correction</option>
        <optgroup label="Correct stage"><option value="unripe">Unripe</option><option value="half">Half ripe</option><option value="ripe">Ripe</option></optgroup>
        <option value="actually_damaged">Actually damaged</option><option value="actually_healthy">Actually healthy</option><option value="not_a_fruit">Not a fruit</option>
      </select><button disabled={!choice || saving}>{saving ? "Saving…" : "Save"}</button></> :
      <small>Feedback needs a scan from the connected detector.</small>}
      {error && <small role="alert">{error}</small>}
    </form>}
    {saved && <div role="status" className="review-toast">Thanks, saved for improving the model</div>}
  </div>;
}
