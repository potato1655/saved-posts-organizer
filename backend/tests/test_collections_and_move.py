"""Milestone 6 tests: collection suggestion priority and confirm-to-move daily cap."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.pipeline.collections import choose_collection
from app.pipeline.reconcile import ReconciledAnalysis


def test_choose_collection_prefers_existing_first():
    reconciled = ReconciledAnalysis(
        about="Sourdough starter tutorial",
        content_type="recipe",
        summary="How to feed sourdough",
        tags=["baking", "bread"],
        suggested_collection="Baking",
        confidence=0.9,
    )
    col, is_new = choose_collection(
        post={"caption": "Bread tutorial"},
        reconciled=reconciled,
        existing_collections=["Recipes", "Fitness", "Baking"],
    )
    assert col == "Baking"
    assert is_new is False

    # When LLM suggests a new name but an existing collection fits by token overlap
    reconciled2 = ReconciledAnalysis(
        about="Home kettlebell routine",
        content_type="fitness",
        summary="Strength workout",
        tags=["fitness", "strength"],
        suggested_collection="Home Gym Ideas",
        confidence=0.85,
    )
    col2, is_new2 = choose_collection(
        post={"caption": "Workout"},
        reconciled=reconciled2,
        existing_collections=["Recipes", "Fitness"],
    )
    assert col2 == "Fitness"
    assert is_new2 is False

    # Propose new only when nothing existing fits
    reconciled3 = ReconciledAnalysis(
        about="Vintage watch restoration",
        content_type="tutorial",
        summary="Repairing mechanical gears",
        tags=["horology", "watches"],
        suggested_collection="Horology",
        confidence=0.85,
    )
    col3, is_new3 = choose_collection(
        post={"caption": "Watch repair"},
        reconciled=reconciled3,
        existing_collections=["Recipes", "Fitness"],
    )
    assert col3 == "Horology"
    assert is_new3 is True


def test_confirm_move_requires_confirmation_and_enforces_daily_cap(tmp_path):
    settings = Settings(
        db_path=str(tmp_path / "cap.db"),
        media_cache_dir=str(tmp_path / "media"),
        debug_output_dir=str(tmp_path / "dbg"),
        llm_provider="mock",
        daily_move_cap=1,
        enable_background_worker=False,
        api_token="test-cap-token",
    )
    app = create_app(settings)
    with TestClient(app, headers={"Authorization": "Bearer test-cap-token"}) as client:
        p1 = client.post("/posts/capture", json={"url": "https://www.instagram.com/p/M1/"}).json()
        p2 = client.post("/posts/capture", json={"url": "https://www.instagram.com/p/M2/"}).json()

        # Unconfirmed move is rejected
        bad = client.post(
            f"/posts/{p1['id']}/confirm-move",
            json={"collection_name": "Recipes", "confirmed_by_user": False},
        )
        assert bad.status_code == 400

        # Confirmed move succeeds
        ok = client.post(
            f"/posts/{p1['id']}/confirm-move",
            json={"collection_name": "Recipes", "confirmed_by_user": True},
        )
        assert ok.status_code == 200
        moved = ok.json()
        assert moved["move_confirmed"] is True
        assert moved["final_collection"] == "Recipes"
        assert moved["moved_at"] is not None
        assert len(moved["correction_history"]) == 1

        # Second move on same day hits daily cap (1)
        capped = client.post(
            f"/posts/{p2['id']}/confirm-move",
            json={"collection_name": "Recipes", "confirmed_by_user": True},
        )
        assert capped.status_code == 429
