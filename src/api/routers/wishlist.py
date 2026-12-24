from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query

from src.api.dependencies import get_wishlist_service
from src.api.schemas import (
    AlertCheckResponse,
    DiscountAlertSchema,
    NotificationLogSchema,
    WishlistAddRequest,
    WishlistItemSchema,
)
from src.services.wishlist_service import WishlistService

router = APIRouter(prefix="/wishlist", tags=["wishlist"])


@router.get("", response_model=list[WishlistItemSchema])
def list_wishlist(
    user_id: str = Query(default="default"),
    wishlist_service: WishlistService = Depends(get_wishlist_service),
) -> list[WishlistItemSchema]:
    items = wishlist_service.list_games(user_id=user_id)
    return [WishlistItemSchema(**asdict(it)) for it in items]


@router.post("", response_model=WishlistItemSchema, status_code=201)
def add_wishlist_item(
    payload: WishlistAddRequest,
    wishlist_service: WishlistService = Depends(get_wishlist_service),
) -> WishlistItemSchema:
    try:
        item = wishlist_service.add_game(
            game_title=payload.game_title,
            target_price=payload.target_price,
            currency=payload.currency,
            user_id=payload.user_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return WishlistItemSchema(**asdict(item))


@router.delete("/{game_title}")
def remove_wishlist_item(
    game_title: str,
    user_id: str = Query(default="default"),
    wishlist_service: WishlistService = Depends(get_wishlist_service),
) -> dict[str, object]:
    deleted = wishlist_service.remove_game(game_title=game_title, user_id=user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Игра '{game_title}' не найдена в вишлисте.")
    return {"status": "deleted", "game_title": game_title}


@router.post("/check-alerts", response_model=AlertCheckResponse)
def check_discount_alerts(
    user_id: str = Query(default="default"),
    wishlist_service: WishlistService = Depends(get_wishlist_service),
) -> AlertCheckResponse:
    events = wishlist_service.check_alerts(user_id=user_id)
    return AlertCheckResponse(
        triggered_count=len(events),
        alerts=[DiscountAlertSchema(**asdict(e)) for e in events],
    )


@router.get("/notifications", response_model=list[NotificationLogSchema])
def list_notifications(
    limit: int = Query(default=20, ge=1, le=100),
    wishlist_service: WishlistService = Depends(get_wishlist_service),
) -> list[NotificationLogSchema]:
    rows = wishlist_service.list_notifications(limit=limit)
    return [NotificationLogSchema(**r) for r in rows]
