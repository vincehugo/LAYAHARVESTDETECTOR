import type { Box } from "../types/detection";
import { FRAME_WIDTH, JPEG_QUALITY } from "./constants";
export type FrameSource = HTMLVideoElement | HTMLImageElement;
export async function preparePhoto(
  file: File,
  signal: AbortSignal,
): Promise<Blob> {
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    try {
      await image.decode();
    } catch {
      throw new Error("This photo could not be opened. Choose a JPEG or PNG.");
    }
    signal.throwIfAborted();
    return await captureFrame(image, FRAME_WIDTH, JPEG_QUALITY);
  } finally {
    URL.revokeObjectURL(url);
  }
}
export function coverRegion(width: number, height: number, viewWidth: number, viewHeight: number): Box {
  const scale = Math.max(viewWidth / width, viewHeight / height);
  const x = (1 - viewWidth / (width * scale)) / 2;
  const y = (1 - viewHeight / (height * scale)) / 2;
  return [x, y, 1 - x, 1 - y];
}

export function viewRegion(frame: FrameSource): Box {
  if (getComputedStyle(frame).objectFit !== "cover") return [0, 0, 1, 1];
  const video = frame instanceof HTMLVideoElement;
  return coverRegion(video ? frame.videoWidth : frame.naturalWidth, video ? frame.videoHeight : frame.naturalHeight,
    frame.clientWidth, frame.clientHeight);
}

export function captureFrame(
  source: FrameSource,
  limit: number,
  quality: number,
  region: Box = [0, 0, 1, 1],
): Promise<Blob> {
  const video = source instanceof HTMLVideoElement;
  const width = video ? source.videoWidth : source.naturalWidth;
  const height = video ? source.videoHeight : source.naturalHeight;
  if (!width || !height)
    throw new Error("The camera is warming up. Try again in a moment.");
  const cropWidth = width * (region[2] - region[0]);
  const cropHeight = height * (region[3] - region[1]);
  const scale = Math.min(1, limit / Math.max(cropWidth, cropHeight));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(cropWidth * scale));
  canvas.height = Math.max(1, Math.round(cropHeight * scale));
  const context = canvas.getContext("2d");
  if (!context)
    throw new Error("Could not capture this frame. Choose a photo instead.");
  context.drawImage(source, width * region[0], height * region[1], cropWidth, cropHeight, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve, reject) =>
    canvas.toBlob(
      (blob) =>
        blob
          ? resolve(blob)
          : reject(new Error("Could not save the photo. Try again.")),
      "image/jpeg",
      quality,
    ),
  );
}
