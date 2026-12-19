"""Milestone 5 tests: local embeddings, sqlite-vec sync, similar-post retrieval, and correction loop."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.pipeline.embeddings import find_similar_posts, update_post_embedding
from app.pipeline.reconcile import build_reconciliation_prompt
from app.pipeline.runner import run_post_analysis
from app.providers.router import ProviderRouter


def test_embeddings_similarity_and_sqlite_vec(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        embedding_backend="hash",
    )
    router = ProviderRouter(settings=settings, db=db)

    # Create 3 past posts across two topics
    p_bread1, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/BREAD1/",
            caption="Sourdough starter hydration guide #sourdough #baking",
            hashtags=["sourdough", "baking"],
        )
    )
    p_bread1 = run_post_analysis(db, settings, router, p_bread1["id"])
    db.update_post_fields(
        p_bread1["id"],
        {"user_note": "75% hydration works best", "final_collection": "Sourdough Recipes"},
    )
    db.add_correction_history(
        p_bread1["id"],
        {"suggested_collection": "Recipes"},
        {"final_collection": "Sourdough Recipes"},
        "75% hydration works best",
        "Want to bake on weekend",
        ["sourdough"],
        "Sourdough Recipes",
    )
    update_post_embedding(db, settings, db.get_post(p_bread1["id"]))

    p_fit, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/FIT1/",
            caption="Kettlebell swings and core mobility workout #fitness #gym",
            hashtags=["fitness", "gym"],
        )
    )
    p_fit = run_post_analysis(db, settings, router, p_fit["id"])
    update_post_embedding(db, settings, p_fit)

    # New sourdough post should rank p_bread1 above p_fit
    p_new, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/BREAD2/",
            caption="Artisan sourdough boule folding technique #baking #bread",
            hashtags=["baking", "bread"],
        )
    )
    similar = find_similar_posts(db, settings, p_new, top_k=2)
    assert len(similar) == 2
    assert similar[0]["id"] == p_bread1["id"]
    assert db.sqlite_vec_enabled is True

    # Ensure outbound prompt excludes similar-post private notes/reasons by default,
    # while keeping collection buckets for category suggestion.
    prompt = build_reconciliation_prompt(
        p_new,
        ocr_text="",
        transcript="",
        audio_classification="none",
        visual_descriptions=[],
        existing_collections=["Sourdough Recipes", "Workouts"],
        similar_posts=similar,
    )
    assert "75% hydration works best" not in prompt
    assert "Want to bake on weekend" not in prompt
    assert "Sourdough Recipes" in prompt


def test_reanalysis_keeps_user_note_local_and_personalizes_collection(tmp_path: Path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    db.ensure_collection("Photography Gear")
    db.ensure_collection("General")
    settings = Settings(
        db_path=str(tmp_path / "test.db"),
        media_cache_dir=str(tmp_path / "media_cache"),
        debug_output_dir=str(tmp_path / "debug_output"),
        llm_provider="mock",
        embedding_backend="hash",
    )
    captured_prompts: list[str] = []

    class SpyRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            captured_prompts.append(prompt)
            return super().generate(prompt, **kwargs)

    router = SpyRouter(settings=settings, db=db)
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/NOTE1/",
            caption="Interesting gadget demo",
        )
    )
    db.update_post_fields(
        post["id"],
        {
            "user_note": "Actually a photography lighting rig for studio shoots",
            "user_reason": "Gear wishlist",
            "user_tags": ["photography"],
        },
    )

    analyzed = run_post_analysis(db, settings, router, post["id"])
    assert all("photography lighting rig for studio shoots" not in p for p in captured_prompts)
    assert all("Gear wishlist" not in p for p in captured_prompts)
    assert analyzed["user_note"] == "Actually a photography lighting rig for studio shoots"
    assert analyzed["user_reason"] == "Gear wishlist"
    assert analyzed["suggested_collection"] == "Photography Gear"
