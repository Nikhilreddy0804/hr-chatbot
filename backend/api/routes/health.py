from fastapi import APIRouter
from backend.models.schemas import HealthResponse
from backend.core.llm import llm_engine
from backend.core.rag import rag_pipeline

router = APIRouter(prefix="/health", tags=["health"])


@router.get("", response_model=HealthResponse)
async def health():
    try:
        doc_count = rag_pipeline.document_count()
        chroma_ready = True
    except Exception:
        doc_count = 0
        chroma_ready = False

    return HealthResponse(
        status="ok",
        model_loaded=llm_engine.is_loaded,
        chroma_ready=chroma_ready,
        document_count=doc_count,
    )
