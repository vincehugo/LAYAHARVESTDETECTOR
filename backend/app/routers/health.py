from fastapi import APIRouter, Request

from ..schemas import HealthResponse
from ..services import llm

router = APIRouter()


@router.get("/health")
async def health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    engine = getattr(request.app.state, "vision", None)
    reachable, available = await llm.check_ollama(settings)
    return HealthResponse(
        status="ok" if engine is not None and reachable and available else "degraded",
        model_loaded=engine is not None,
        model_path=str(settings.model_path),
        classes=[name for _, name in sorted(engine.names.items())] if engine is not None else [],
        ollama_reachable=reachable,
        ollama_model=settings.ollama_model,
        ollama_model_available=available,
    )
