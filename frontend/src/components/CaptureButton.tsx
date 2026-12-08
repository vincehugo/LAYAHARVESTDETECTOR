import { Camera, LoaderCircle } from "lucide-react";
export function CaptureButton({ onClick, busy, label }: { onClick: () => void; busy: boolean; label: string }) {
  return <button aria-label={label} title={label} className="capture-ring" disabled={busy} onClick={onClick}>
    <span>{busy ? <LoaderCircle className="spin" /> : <Camera size={28} strokeWidth={1.7}/>}</span>
  </button>;
}

