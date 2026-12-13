"""Milestone 7 tests: separate fact-check pass, opinion filtering, and user-note isolation."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.db import Database
from app.models import PostCaptureRequest
from app.pipeline.factcheck import run_fact_check_pass
from app.providers.router import ProviderRouter


def test_factcheck_ignores_opinions(tmp_path: Path):
    db = Database(tmp_path / "fc.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "fc.db"), llm_provider="mock")
    router = ProviderRouter(settings=settings, db=db)

    results, status = run_fact_check_pass(
        router,
        {"id": "p1", "user_note": "I love this"},
        ["In my opinion this is the best ever coffee shop."],
        search_fn=lambda _q: [{"title": "X", "url": "https://example.com", "snippet": "Y"}],
    )
    assert status == "not_applicable"
    assert results == []


def test_factcheck_labels_disputed_and_supported_with_sources_and_ignores_user_note(tmp_path: Path):
    db = Database(tmp_path / "fc2.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "fc2.db"), llm_provider="mock")

    seen_prompts: list[str] = []

    class SpyRouter(ProviderRouter):
        def generate(self, prompt: str, **kwargs):
            seen_prompts.append(prompt)
            return super().generate(prompt, **kwargs)

    router = SpyRouter(settings=settings, db=db)
    post, _ = db.upsert_captured_post(
        PostCaptureRequest(
            url="https://www.instagram.com/p/FC1/",
            caption="City transit ridership rose 40 percent in 2025.",
        )
    )
    db.update_post_fields(post["id"], {"user_note": "My friend told me this is 100% true!"})
    post = db.get_post(post["id"])

    def fake_search(q: str):
        if "hoax" in q.lower() or "moon" in q.lower():
            return [
                {
                    "title": "Fact Check: Viral clip is old footage",
                    "url": "https://example.org/debunk",
                    "snippet": "Fact checkers debunk this viral video as old footage from 2018.",
                }
            ]
        return [
            {
                "title": "Transit Annual Report 2025",
                "url": "https://example.gov/transit-2025",
                "snippet": "Official ridership data shows a 40% increase in 2025.",
            }
        ]

    results, status = run_fact_check_pass(
        router,
        post,
        [
            "City transit ridership rose 40 percent in 2025.",
            "Viral moon base clip is breaking news.",
        ],
        search_fn=fake_search,
    )

    assert status == "checked"
    assert len(results) == 2
    assert results[0]["verdict"] == "supported"
    assert results[0]["sources"][0]["url"] == "https://example.gov/transit-2025"
    assert results[1]["verdict"] == "disputed"
    assert results[1]["sources"][0]["url"] == "https://example.org/debunk"

    # User note must NEVER be included in the fact-check prompt
    assert all("My friend told me" not in p for p in seen_prompts)
    assert post["user_note"] == "My friend told me this is 100% true!"


def test_factcheck_no_search_results_is_unverifiable(tmp_path: Path):
    db = Database(tmp_path / "fc3.db")
    db.init_schema()
    settings = Settings(db_path=str(tmp_path / "fc3.db"), llm_provider="mock")
    router = ProviderRouter(settings=settings, db=db)

    results, status = run_fact_check_pass(
        router,
        {"id": "p3"},
        ["Rare deep sea fish discovered in 2026 weighs 400kg."],
        search_fn=lambda _q: [],
    )
    assert status == "checked"
    assert len(results) == 1
    assert results[0]["verdict"] == "unverifiable"
    assert results[0]["sources"] == []
