from fastapi import APIRouter, Request, UploadFile

from ..schemas import DetectResponse, ErrorResponse
from ..services.verdict import filter_detections
from ..services.vision import infer_upload

router = APIRouter()
UPLOAD_ERRORS = {
    400: {"model": ErrorResponse, "description": "Invalid upload"},
    413: {"model": ErrorResponse, "description": "Image too large"},
    415: {"model": ErrorResponse, "description": "Unsupported image"},
}


@router.post("/live", responses=UPLOAD_ERRORS)
async def detect(request: Request, file: UploadFile) -> DetectResponse:
    settings = request.app.state.settings
    async with request.app.state.inference_lock:
        image, raw, inference_ms = await infer_upload(file, settings, request.app.state.vision)
    detections = filter_detections(raw, settings.conf_threshold)
    request.state.detection_count = len(detections)
    request.state.inference_ms = inference_ms
    return DetectResponse(image=image, detections=detections, inference_ms=inference_ms)
