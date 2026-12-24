from fastapi import APIRouter, Depends

from src.api.dependencies import ServiceContainer, get_container
from src.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(container: ServiceContainer = Depends(get_container)) -> HealthResponse:
    pg_ok = container.postgres_repo.ping()
    qdrant_ok = container.qdrant_repo.ping()
    points = container.qdrant_repo.count() if qdrant_ok else 0
    lf_enabled = bool(
        container.settings.langfuse_public_key and container.settings.langfuse_secret_key
    )
    return HealthResponse(
        status="ok" if (pg_ok and qdrant_ok) else "degraded",
        postgres=pg_ok,
        qdrant=qdrant_ok,
        qdrant_points=points,
        langfuse_enabled=lf_enabled,
    )
