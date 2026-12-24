from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException

from src.api.dependencies import get_agent_service
from src.api.schemas import ChatRequest, ChatResponse, GameChunkSchema, ToolInvocationSchema
from src.services.agent_service import SteamAgentService

router = APIRouter(prefix="/chat", tags=["agent"])


@router.post("", response_model=ChatResponse)
def chat_with_agent(
    payload: ChatRequest,
    agent_service: SteamAgentService = Depends(get_agent_service),
) -> ChatResponse:
    try:
        result = agent_service.chat(
            message=payload.message,
            thread_id=payload.thread_id,
            user_id=payload.user_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ошибка выполнения агента: {exc}") from exc

    return ChatResponse(
        thread_id=result.thread_id,
        answer=result.answer,
        tools_called=[ToolInvocationSchema(**asdict(t)) for t in result.tools_called],
        retrieved_chunks=[GameChunkSchema(**asdict(c)) for c in result.retrieved_chunks],
        latency_ms=result.latency_ms,
        trace_id=result.trace_id,
    )
