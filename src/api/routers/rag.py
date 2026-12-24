from dataclasses import asdict

from fastapi import APIRouter, Depends

from src.api.dependencies import get_rag_service
from src.api.schemas import GameChunkSchema, RagSearchRequest, RagSearchResponse
from src.services.rag_service import RagService

router = APIRouter(prefix="/rag", tags=["rag"])


@router.post("/search", response_model=RagSearchResponse)
def search_games_rag(
    payload: RagSearchRequest,
    rag_service: RagService = Depends(get_rag_service),
) -> RagSearchResponse:
    chunks = rag_service.search_games(
        query=payload.query,
        top_k=payload.top_k,
        min_score=payload.min_score,
    )
    return RagSearchResponse(
        query=payload.query,
        chunks=[GameChunkSchema(**asdict(c)) for c in chunks],
    )
