import type { Settings } from "./settings";
import type { Box } from "../types/detection";
import type { Verdict } from "../types/api";
import type { ApiOutline, Crop, OutlineDetection, OutlineMode } from "../types/outline";
import { verdictColors, verdictInfo, cropName } from "./constants";

export const cropNames = { tomato: "Tomato", chili: "Chili", bellpepper: "Bell pepper" };
export const crops = Object.keys(cropNames) as Crop[];
export const apiOutline: Record<OutlineMode, ApiOutline> = { box: "none", ellipse: "ellipse", polygon: "sam" };
export const photoTypes = ["image/jpeg", "image/png", "image/webp"];

export function photoError(file: Pick<File, "size" | "type">) {
  if (file.size > 10 * 1024 * 1024) return "This photo exceeds 10 MB. Choose a smaller photo.";
  if (!photoTypes.includes(file.type)) return "Choose a JPEG, PNG or WebP photo.";
  if (!file.size) return "This photo is empty. Choose a different photo.";
  return "";
}

export function outlineLabel(item: OutlineDetection) {
  if (item.crop === null) return `Defect (unlinked) ${item.defect_conf?.toFixed(2) ?? ""}`;
  return `${cropNames[item.crop]} ${item.stage} ${item.main_conf?.toFixed(2) ?? ""}`;
}

export function outlineStatus(item: OutlineDetection) {
  if (item.status) return verdictInfo[item.status].label;
  if (item.crop === null) return "Unlinked";
  if (item.defective) return "Defective";
  if (item.possible_damage) return "Possible damage";
  return "No damage flagged";
}

export interface DrawingFruit {
  id: number;
  crop: string | null;
  status?: Verdict;
  box: Box;
  main_conf: number | null;
  polygon?: OutlineDetection["polygon"];
  ellipse: OutlineDetection["ellipse"];
  linked_defects?: {box: Box}[];
}

type Pill = [number, number, number, number];

export function labelPosition(x: number, y: number, w: number, h: number, width: number, height: number, placed: Pill[] = []) {
  const left = Math.max(0, Math.min(x, width - w));
  const top = Math.max(0, Math.min(y >= h ? y - h : y, height - h));
  const fits = (row: number) => row >= 0 && row + h <= height && placed.every(([px, py, pw, ph]) =>
    left + w <= px || px + pw <= left || row + h <= py || py + ph <= row);
  if (fits(top)) return [left, top];
  for (let offset = h + 2; offset <= height; offset += h + 2) {
    if (fits(top + offset)) return [left, top + offset];
    if (fits(top - offset)) return [left, top - offset];
  }
  // A crowded column may still have a gap between pills, or room beside it.
  for (const col of [left, ...placed.flatMap(([px,,pw]) => [px+pw+2, px-w-2])]) {
    if (col < 0 || col+w > width) continue;
    for (const row of [0, height-h, ...placed.map(([,py,,ph]) => py+ph+2)]) {
      if (row >= 0 && row+h <= height && placed.every(([px,py,pw,ph]) =>
        col+w <= px || px+pw <= col || row+h <= py || py+ph <= row)) return [col,row];
    }
  }
  return [left, top];
}

export function drawOutlines(ctx: CanvasRenderingContext2D, width: number, height: number, items: DrawingFruit[],
  settings: Settings, selected: number | null, unlinked: {box: Box}[] = []) {
  ctx.clearRect(0, 0, width, height);
  const placed: Pill[] = [];
  const labels: {text:string; color:string; rect:Pill}[] = [];
  if (settings.spots) {
    ctx.save(); ctx.strokeStyle = "#ffce84"; ctx.lineWidth = 1; ctx.setLineDash([4, 4]);
    for (const {box:[l,t,r,b]} of unlinked) ctx.strokeRect(l*width, t*height, (r-l)*width, (b-t)*height);
    ctx.restore();
  }
  for (const item of items) {
    if (!item.crop || !item.status) continue;
    const color = verdictColors[item.status];
    const [l,t,r,b] = item.box;
    ctx.save();
    ctx.globalAlpha = selected === null || selected === item.id ? 1 : .5;
    ctx.beginPath();
    if (settings.shape === "box") ctx.rect(l*width,t*height,(r-l)*width,(b-t)*height);
    else if (settings.shape === "polygon" && item.polygon?.length) {
      item.polygon.forEach(([x,y], i) => i === 0 ? ctx.moveTo(x*width,y*height) : ctx.lineTo(x*width,y*height));
      ctx.closePath();
    } else {
      const {cx,cy,rx,ry,angle} = item.ellipse;
      ctx.ellipse(cx*width,cy*height,rx*width,ry*height,angle*Math.PI/180,0,2*Math.PI);
    }
    if (settings.fill) {ctx.fillStyle = color + "30"; ctx.fill();}
    ctx.lineWidth = 2.5; ctx.strokeStyle = color; ctx.lineJoin = "round"; ctx.stroke();
    if (settings.spots) {
      ctx.clip();
      for (const [i,spot] of (item.linked_defects ?? []).entries()) {
        const [x,y,right,bottom] = spot.box;
        const cx = (x+right)*width/2, cy = (y+bottom)*height/2;
        const rx = Math.min((right-x)/2, (r-l)*.18) * width;
        const ry = Math.min((bottom-y)/2, (b-t)*.18) * height;
        ctx.beginPath(); ctx.ellipse(cx,cy,rx,ry,0,0,Math.PI*2);
        ctx.lineWidth = 1.25; ctx.strokeStyle = item.status === "damaged" ? "#ffd3cd" : "#ffebc7"; ctx.stroke();
        ctx.fillStyle = ctx.strokeStyle; ctx.beginPath(); ctx.arc(cx,cy,6.5,0,Math.PI*2); ctx.fill();
        ctx.fillStyle = "#17291e"; ctx.font = "bold 10px sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(String(i+1),cx,cy,12);
      }
    }
    ctx.restore();
    if (settings.labels) {
      const confidence = settings.confidence && item.main_conf !== null ? " " + item.main_conf.toFixed(2) : "";
      const text = item.id + ". " + cropName(item.crop) + " - " + verdictInfo[item.status].label + confidence;
      ctx.font = "600 13px Barlow, sans-serif";
      const w = Math.min(width, Math.ceil(ctx.measureText(text).width)+16), h = Math.min(22,height);
      const [x,y] = labelPosition(l*width,t*height,w,h,width,height,placed);
      const rect: Pill = [x,y,w,h];
      placed.push(rect); labels.push({text,color,rect});
    }
  }
  for (const {text,color,rect:[x,y,w,h]} of labels) {
    ctx.beginPath(); ctx.roundRect(x,y,w,h,Math.min(6,w/2,h/2)); ctx.fillStyle = color; ctx.fill();
    ctx.fillStyle = "#13241a"; ctx.textBaseline = "middle"; ctx.fillText(text,x+8,y+h/2,Math.max(1,w-14));
  }
}

