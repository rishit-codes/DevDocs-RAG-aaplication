from fastapi import APIRouter, HTTPException

from rag_app.core.config import get_settings
from rag_app.core.models import AskRequest, AskResponse
from rag_app.services.retrieval import RetrievalService, service_status

router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready")
def ready() -> dict[str, str | int]:
    settings = get_settings()
    service = RetrievalService(settings)
    return service_status(service)


@router.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    settings = get_settings()
    try:
        service = RetrievalService(settings)
        return service.answer(request.question)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc
