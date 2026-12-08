from time import perf_counter

from fastapi import APIRouter, HTTPException, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from ml.scripts.combined_inference import CONF_DEFECT, CONF_MAIN, LINK_THRESHOLD, DefectMode, harvest_summary

from ..schemas import CombinedHealth, CombinedResponse, ImageInfo, OutlineMode, DetectionThresholds
from ..services import combined
from ..services.vision import decode_upload
from .detect import UPLOAD_ERRORS

router = APIRouter()
public_router = APIRouter()


@public_router.get("/health")
async def combined_health(request: Request) -> CombinedHealth:
    engine = request.app.state.combined
    if engine is None:
        return CombinedHealth(status="degraded", device=None, models_loaded=False)
    device = f"cuda:{engine.device}" if isinstance(engine.device, int) else engine.device
    return CombinedHealth(status="ok", device=device, models_loaded=True)


@router.post("/combined", include_in_schema=False)
@router.post("/detect", responses=UPLOAD_ERRORS)
async def analyze_photo(
    request: Request, file: UploadFile, outline: OutlineMode = "ellipse", defect_mode: DefectMode = "both",
    conf_main: float = Query(CONF_MAIN, ge=0.20, le=0.80),
    check_conf: float | None = Query(None, ge=0.20, le=0.80),
    conf_defect: float | None = Query(None, ge=0.20, le=0.80, deprecated=True),
    link_threshold: float = Query(LINK_THRESHOLD, ge=0, le=1),
    damaged_conf: float = Query(0.75, ge=0.40, le=0.95), strict: bool = True,
) -> CombinedResponse:
    if check_conf is None:
        check_conf = conf_defect if conf_defect is not None else CONF_DEFECT
    elif conf_defect is not None and conf_defect != check_conf:
        raise HTTPException(400, "Conflicting check_conf and legacy conf_defect values.")
    if check_conf >= damaged_conf:
        raise HTTPException(400, "check_conf must be less than damaged_conf.")
    thresholds = DetectionThresholds(conf_main=conf_main, check_conf=check_conf, damaged_conf=damaged_conf)
    engine = request.app.state.combined
    if engine is None:
        raise HTTPException(503, "Load the main and defect checkpoints on the backend, then restart it.")
    with await decode_upload(file, request.app.state.settings, combined=True) as image:
        async with request.app.state.inference_lock:
            started = perf_counter()
            prediction = await run_in_threadpool(
                combined.predict_image, engine, image, outline,
                conf_main=conf_main, check_conf=check_conf, defect_mode=defect_mode, link_threshold=link_threshold,
                damaged_conf=damaged_conf, strict=strict,
            )
            elapsed = round((perf_counter() - started) * 1000, 2)
        rows = prediction.detections
        request.state.detection_count = len(rows)
        request.state.inference_ms = elapsed
        fallbacks = sum(row["shape_type"] == "ellipse" for row in rows) if outline == "sam" else 0
        return CombinedResponse(
            image=ImageInfo(width=image.width, height=image.height), detections=rows, suppressed=prediction.suppressed,
            unlinked_defects=prediction.unlinked_defects,
            thresholds=thresholds, summary=harvest_summary(rows), timing_ms=elapsed,
            sam_available=engine.sam is not None, sam_fallbacks=fallbacks,
        )
