from fastapi import APIRouter, HTTPException
from backend.models.schemas import ChatRequest, ChatResponse
from backend.core.llm import llm_engine
from backend.core.rag import rag_pipeline
import logging

router = APIRouter(prefix="/chat", tags=["chat"])
logger = logging.getLogger(__name__)

# In-memory session store (replace with Redis for production)
_sessions: dict[str, list[dict]] = {}


@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        session_history = _sessions.get(request.session_id, [])

        # Merge passed history with session history
        if request.history:
            session_history = [h.model_dump() for h in request.history]

        # RAG retrieval
        sources = []
        context = ""
        if request.use_rag:
            sources = rag_pipeline.retrieve(request.message)
            context = rag_pipeline.build_context(sources)

        # Generate answer
        answer = llm_engine.generate(
            user_message=request.message,
            context=context,
            history=session_history,
        )

        # Update session
        session_history.append({"role": "user", "content": request.message})
        session_history.append({"role": "assistant", "content": answer})
        _sessions[request.session_id] = session_history[-20:]  # keep last 20 turns

        return ChatResponse(
            answer=answer,
            session_id=request.session_id,
            sources=sources,
            model_used=llm_engine.model_name,
        )

    except Exception as e:
        logger.error(f"Chat error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/session/{session_id}")
async def clear_session(session_id: str):
    _sessions.pop(session_id, None)
    return {"message": f"Session {session_id} cleared"}
