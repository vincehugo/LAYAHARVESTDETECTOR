from time import perf_counter

from fastapi import APIRouter, Request, UploadFile

from ..schemas import AnalyzeResponse
from ..services import llm
from ..services.verdict import build_verdict
from ..services.vision import infer_upload
from .detect import UPLOAD_ERRORS

router = APIRouter()


@router.post("/analyze", responses=UPLOAD_ERRORS)
async def analyze(request: Request, file: UploadFile) -> AnalyzeResponse:
    settings = request.app.state.settings
    async with request.app.state.inference_lock:
        image, raw, inference_ms = await infer_upload(file, settings, request.app.state.vision)
    verdict = build_verdict(raw, settings.conf_threshold, settings.uncertain_below)
    request.state.detection_count = len(verdict["items"])
    request.state.inference_ms = inference_ms

    started = perf_counter()
    summary, source = await llm.summarize(verdict, settings)
    llm_ms = 0.0 if verdict["overall"] == "retake" else round((perf_counter() - started) * 1000, 2)
    request.state.llm_ms = llm_ms
    request.state.summary_source = source
    return AnalyzeResponse(
        image=image,
        overall=verdict["overall"],
        items=verdict["items"],
        per_veggie=verdict["per_veggie"],
        damaged_count=verdict["damaged_count"],
        summary=summary,
        summary_source=source,
        inference_ms=inference_ms,
        llm_ms=llm_ms,
    )
