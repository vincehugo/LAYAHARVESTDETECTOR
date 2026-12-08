import type { ReactNode, RefObject } from "react";
import { Scan, Sprout } from "lucide-react";
export function CameraView({ video, still, sample, ready, onLoad, chip, children }: {
  video: RefObject<HTMLVideoElement>; still: RefObject<HTMLImageElement>; sample: string | null; ready: boolean;
  onLoad: () => void; chip: string; children: ReactNode;
}) {
  return <section className="field-view" aria-label="Vegetable viewfinder">
    <video ref={video} muted autoPlay playsInline className={ready && !sample ? "visible" : ""} />
    {sample && <img className={sample === "/tomato-vine.webp" ? "view-sample" : "view-sample fixture"} ref={still} src={sample} onLoad={onLoad} alt="Sample vegetable scene" />}
    <div className="view-shade" />
    <div className="view-top"><span className="view-tag"><span className="status-dot"/>{sample ? "Demo view" : ready ? "Live view" : "Photo mode"}</span><Scan size={23} aria-hidden="true"/></div>
    <div className="target"><i/><i/><i/><i/><span className="aim" aria-hidden="true">+</span>
      {chip && <span className="crop-chip"><Sprout size={16}/>{chip}</span>}</div>
    {children}
  </section>;
}

