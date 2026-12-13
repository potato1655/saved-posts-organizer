"""Milestone 1 tests: health endpoint, SQLite schema, and core DB operations."""

from __future__ import annotations

from app.models import PostCaptureRequest


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["db_ok"] is True
    assert data["provider_mode"] == "mock"
    assert data["queue_depth"] == 0


def test_db_schema_and_upsert_post(app):
    db = app.state.db
    payload = PostCaptureRequest(
        url="https://www.instagram.com/p/C12345/",
        author="chef_test",
        caption="Quick sourdough recipe #bread #baking",
        hashtags=["bread", "baking"],
        media_urls=["https://example.com/img1.jpg"],
        media_type="image",
        existing_collections=["Recipes", "Fitness"],
    )
    post, is_new = db.upsert_captured_post(payload)
    assert is_new is True
    assert post["status"] == "pending_analysis"
    assert post["author"] == "chef_test"
    assert post["hashtags"] == ["bread", "baking"]

    # Upsert same URL preserves ID and updates raw payload cleanly
    payload2 = PostCaptureRequest(
        url="https://www.instagram.com/p/C12345",
        author="chef_test",
        caption="Updated sourdough recipe",
        hashtags=["bread", "baking", "sourdough"],
    )
    post2, is_new2 = db.upsert_captured_post(payload2)
    assert is_new2 is False
    assert post2["id"] == post["id"]
    assert post2["caption"] == "Updated sourdough recipe"

    cols = db.list_collections()
    names = {c["name"] for c in cols}
    assert {"Recipes", "Fitness"}.issubset(names)
