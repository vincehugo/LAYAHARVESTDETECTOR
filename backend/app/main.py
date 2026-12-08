import asyncio
import logging
from contextlib import asynccontextmanager, suppress
from typing import AsyncIterator, Awaitable, Callable

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from torch.cuda import OutOfMemoryError

from .config import Settings
from .routers import analyze, combined as combined_route, detect, feedback, health
from .services import combined, llm, vision

logger = logging.getLogger("uvicorn.error").getChild("harvest")

DOCS_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Harvest Detector API</title>
<main>
  <h1>Harvest Detector API</h1>
  <p><a href="/health">Health</a> · <a href="/openapi.json">OpenAPI schema</a></p>
  <form id="upload">
    <label for="file">Select an image</label>
    <input id="file" name="file" type="file" accept="image/jpeg,image/png,image/webp" required>
    <button type="submit" value="detect">Detect</button>
    <button type="submit" value="analyze">Analyze</button>
  </form>
  <pre id="result" aria-live="polite" style="white-space: pre-wrap"></pre>
</main>
<script>
  const form = document.getElementById("upload");
  const result = document.getElementById("result");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    result.textContent = "Processing image…";
    try {
      const response = await fetch("/api/" + event.submitter.value, {
        method: "POST", body: new FormData(form)
      });
      const body = await response.json();
      result.textContent = response.status + "\\n" + JSON.stringify(body, null, 2);
    } catch (error) {
      result.textContent = error.message;
    }
  });
</script>
</html>
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings if settings is not None else Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.inference_lock = asyncio.Lock()
        try:
            app.state.vision = await run_in_threadpool(vision.load_vision, settings)
        except RuntimeError as error:
            app.state.vision = None
            logger.warning("Live camera detector unavailable: %s", error)
        app.state.combined = await run_in_threadpool(combined.load_combined, settings)
        settings._summary_prompt = llm.load_prompt()
        warm_up = asyncio.create_task(llm.warm_up(settings))
        try:
            yield
        finally:
            warm_up.cancel()
            with suppress(asyncio.CancelledError):
                await warm_up

    api = FastAPI(
        title="Harvest Detector API", lifespan=lifespan,
        docs_url=None, redoc_url=None,
    )
    api.state.settings = settings
    api.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @api.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        return JSONResponse({"error": str(error.detail)}, status_code=error.status_code, headers=error.headers)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        if any(item["loc"][0] == "query" for item in error.errors()):
            return JSONResponse({"error": "Check the outline, defect mode and allowed confidence ranges."}, status_code=400)
        if request.url.path == "/api/feedback" and not any(item["loc"][-1] == "file" for item in error.errors()):
            return JSONResponse({"error": "Send detections, a fruit_id, and a supported correction."}, status_code=400)
        return JSONResponse({"error": "Send an image in the multipart field named 'file'."}, status_code=400)

    @api.exception_handler(OutOfMemoryError)
    async def out_of_gpu_memory(request: Request, error: OutOfMemoryError) -> JSONResponse:
        logger.warning("CUDA ran out of memory at %s", request.url.path)
        return JSONResponse({"error": "The GPU ran out of memory. Close other GPU apps and retry with ellipse outlines."},
                            status_code=503)

    @api.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        logger.error("Unhandled error at %s", request.url.path, exc_info=error)
        return JSONResponse({"error": "The server could not process the request."}, status_code=500)

    @api.middleware("http")
    async def request_log(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        try:
            return await call_next(request)
        finally:
            logger.info(
                "%s %s detections=%s inference_ms=%s llm_ms=%s summary_source=%s",
                request.method,
                request.url.path,
                getattr(request.state, "detection_count", 0),
                getattr(request.state, "inference_ms", 0.0),
                getattr(request.state, "llm_ms", 0.0),
                getattr(request.state, "summary_source", "-"),
            )

    @api.get("/docs", response_class=HTMLResponse, include_in_schema=False)
    async def docs() -> str:
        return DOCS_HTML

    for router in (health.router, detect.router, analyze.router, combined_route.router, feedback.router):
        api.include_router(router, prefix="/api")
    api.include_router(combined_route.public_router)
    return api


app = create_app()
