"""Collection listing and creation routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from app.models import CollectionCreateRequest, CollectionResponse

router = APIRouter(prefix="/collections", tags=["collections"])


@router.get("", response_model=list[CollectionResponse])
def list_collections(request: Request) -> list[CollectionResponse]:
    db = request.app.state.db
    return [CollectionResponse(**c) for c in db.list_collections()]


@router.post("", response_model=CollectionResponse, status_code=201)
def create_collection(payload: CollectionCreateRequest, request: Request) -> CollectionResponse:
    db = request.app.state.db
    col = db.ensure_collection(
        name=payload.name,
        description=payload.description,
        is_existing_instagram=payload.is_existing_instagram,
    )
    return CollectionResponse(**col)
