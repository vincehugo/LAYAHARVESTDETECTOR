import logging
import os
from io import BytesIO
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Sequence

import yaml
from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import open as open_uploaded_image
from starlette.concurrency import run_in_threadpool

from ..config import PROJECT_ROOT, Settings
from ..schemas import Box, ImageInfo, RawDetection

if TYPE_CHECKING:
    from ultralytics import YOLO

logger = logging.getLogger(__name__)
CLASSES_PATH = PROJECT_ROOT / "ml" / "configs" / "classes.yaml"
PHOTO_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
PHOTO_LIMIT = 10 * 1024 * 1024


def class_names_by_id(names: dict | list) -> dict[int, str]:
    if isinstance(names, list):
        return dict(enumerate(names))
    return {int(key): value for key, value in names.items()}


class Vision:
    def __init__(self, model: "YOLO", imgsz: int) -> None:
        self.model = model
        self.imgsz = imgsz
        self.names = class_names_by_id(model.names)
        self._lock = Lock()

    def predict(self, image: Image.Image) -> list[RawDetection]:
        with self._lock:
            result, = self.model.predict(image, conf=0.25, imgsz=self.imgsz, agnostic_nms=True, verbose=False)
            if result.boxes is None:
                return []
            boxes = result.boxes.xyxy.tolist()
            classes = result.boxes.cls.tolist()
            confidences = result.boxes.conf.tolist()

        width, height = image.size
        detections: list[RawDetection] = []
        for box, class_id, confidence in zip(boxes, classes, confidences):
            x1, y1, x2, y2 = clamp_box(box, width, height)
            detections.append({
                "class_name": self.names[int(class_id)],
                "confidence": confidence,
                "box_norm": (x1 / width, y1 / height, x2 / width, y2 / height),
                "box_px": (x1, y1, x2, y2),
            })
        return detections


def clamp_box(box: Sequence[float], width: int, height: int) -> Box:
    x1, y1, x2, y2 = box
    return (
        min(max(x1, 0.0), width), min(max(y1, 0.0), height),
        min(max(x2, 0.0), width), min(max(y2, 0.0), height),
    )


def load_vision(settings: Settings) -> Vision:
    path = settings.model_path
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError(
            f"Trained YOLO weights are missing or empty at {path}. "
            "Put weights at models/current.pt or run python ml/scripts/set_current.py v1."
        )
    os.environ["YOLO_OFFLINE"] = "true"
    os.environ["YOLO_AUTOINSTALL"] = "false"
    from ultralytics import YOLO

    engine = Vision(YOLO(str(path), task="detect"), settings.imgsz)
    try:
        with CLASSES_PATH.open(encoding="utf-8") as file:
            expected = class_names_by_id(yaml.safe_load(file)["names"])
        if expected != engine.names:
            logger.warning("Model classes differ from %s. Using checkpoint classes: %s", CLASSES_PATH, engine.names)
    except (OSError, TypeError, KeyError, ValueError, AttributeError, yaml.YAMLError) as error:
        logger.warning("Could not compare checkpoint classes with %s: %s", CLASSES_PATH, error)
    return engine


def decode_image(data: bytes, max_side: int | None = 1280, expected_format: str | None = None) -> Image.Image:
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    try:
        # Keep the original decoder when Ultralytics patches Image.open to install HEIF support on demand.
        with open_uploaded_image(BytesIO(data)) as original:
            if expected_format is not None and original.format != expected_format:
                raise HTTPException(415, "Upload a JPEG, PNG or WebP file with the matching content type.")
            if Image.MAX_IMAGE_PIXELS is not None and original.width * original.height > Image.MAX_IMAGE_PIXELS:
                raise HTTPException(413, "The image dimensions are too large.")
            image = ImageOps.exif_transpose(original).convert("RGB")
        if max_side is not None:
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return image
    except UnidentifiedImageError as error:
        raise HTTPException(415, "Upload a supported image file.") from error
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise HTTPException(413, "The image dimensions are too large.") from error
    except (OSError, ValueError, SyntaxError) as error:
        raise HTTPException(400, "The uploaded image could not be decoded.") from error


async def decode_upload(upload: UploadFile, settings: Settings, *, combined: bool = False, full_size: bool = False) -> Image.Image:
    limit = min(settings.max_upload_bytes, PHOTO_LIMIT) if combined else settings.max_upload_bytes
    too_large = HTTPException(413, f"Image exceeds the {limit / (1024 * 1024):g} MB upload limit.")
    if upload.size is not None and upload.size > limit:
        raise too_large
    data = await upload.read(limit + 1)
    if len(data) > limit:
        raise too_large
    expected = None
    if combined and data:
        expected = PHOTO_FORMATS.get(upload.content_type)
        if expected is None:
            raise HTTPException(415, "Upload a JPEG, PNG or WebP file.")
    max_side = None if full_size else 2000 if combined else 1280
    return await run_in_threadpool(decode_image, data, max_side, expected)


async def infer_upload(
    upload: UploadFile, settings: Settings, engine: Vision | None
) -> tuple[ImageInfo, list[RawDetection], float]:
    if engine is None:
        raise HTTPException(503, "The live camera model is unavailable.")
    with await decode_upload(upload, settings) as image:
        started = perf_counter()
        detections = await run_in_threadpool(engine.predict, image)
        inference_ms = round((perf_counter() - started) * 1000, 2)
        return ImageInfo(width=image.width, height=image.height), detections, inference_ms
