"""Store opt-in corrections on the machine running Harvest Lens."""

import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal
from uuid import uuid4

from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from ..config import PROJECT_ROOT
from ..schemas import CombinedResponse
from ..services.vision import decode_upload

router = APIRouter()
FEEDBACK_ROOT = PROJECT_ROOT / "feedback"
Correction = Literal["unripe", "half", "ripe", "actually_damaged", "actually_healthy", "not_a_fruit"]


def save_feedback(image, upload, detection, fruit_id, correction):
    day = FEEDBACK_ROOT / date.today().strftime("%Y%m%d")
    day.mkdir(parents=True, exist_ok=True)
    sample_id = str(uuid4())
    # Publish the three files together so an export never sees a partial correction.
    with TemporaryDirectory(dir=day, prefix=".pending-") as temporary:
        staging = Path(temporary) / sample_id
        staging.mkdir()
        if upload.content_type == "image/jpeg":
            upload.file.seek(0)
            (staging / "image.jpg").write_bytes(upload.file.read())
        else:
            image.save(staging / "image.jpg", quality=95)
        (staging / "detections.json").write_text(detection.model_dump_json(indent=2), encoding="utf-8")
        (staging / "correction.json").write_text(
            json.dumps({"fruit_id": fruit_id, "correction": correction}, indent=2), encoding="utf-8"
        )
        staging.rename(day / sample_id)
    return sample_id


@router.post("/feedback", status_code=201)
async def feedback(request: Request, file: UploadFile, detections: str = Form(),
                   fruit_id: int = Form(gt=0), correction: Correction = Form()):
    with await decode_upload(file, request.app.state.settings, combined=True, full_size=True) as image:
        try:
            detection = CombinedResponse.model_validate_json(detections)
        except ValidationError as exc:
            raise HTTPException(400, "Send the original detection response.") from exc
        if not any(item.id == fruit_id for item in detection.detections):
            raise HTTPException(400, "The selected fruit is missing from the detection response.")
        sample_id = await run_in_threadpool(save_feedback, image, file, detection, fruit_id, correction)
    return {"id": sample_id}
