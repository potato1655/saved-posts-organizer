"""Milestone 2 tests: capture post endpoint, listing, lookup by URL, updates, and collections."""

from __future__ import annotations


def test_capture_and_fetch_post(client):
    payload = {
        "url": "https://www.instagram.com/p/C9xyz/",
        "author": "science_daily",
        "caption": "New battery breakthrough #energy #science",
        "hashtags": ["energy", "science"],
        "posted_at": "2026-10-01T12:00:00Z",
        "top_comments": [{"author": "skeptic", "text": "Old footage from 2022!", "likes": 12}],
        "media_urls": [{"url": "https://example.com/p1.jpg", "kind": "image", "index": 0}],
        "media_type": "image",
        "existing_collections": ["Science", "Tech"],
        "source": "save_click",
    }
    resp = client.post("/posts/capture", json=payload)
    assert resp.status_code == 201
    post = resp.json()
    assert post["status"] == "pending_analysis"
    assert post["author"] == "science_daily"
    assert len(post["top_comments"]) == 1

    # Queue should have 1 job queued
    h = client.get("/health").json()
    assert h["queue_depth"] == 1

    # Lookup by URL
    by_url = client.get("/posts/by-url", params={"url": "https://www.instagram.com/p/C9xyz"})
    assert by_url.status_code == 200
    assert by_url.json()["id"] == post["id"]

    # List posts
    listed = client.get("/posts").json()
    assert len(listed) == 1

    # Collections populated
    cols = client.get("/collections").json()
    assert {c["name"] for c in cols} == {"Science", "Tech"}


def test_patch_post_records_correction_history_and_reanalyze(client):
    resp = client.post(
        "/posts/capture",
        json={"url": "https://www.instagram.com/reel/R123/", "caption": "Test reel", "media_type": "reel"},
    )
    post_id = resp.json()["id"]

    patch_resp = client.patch(
        f"/posts/{post_id}",
        json={
            "user_reason": "Want to try this workout",
            "user_note": "Focus on form cues",
            "user_tags": ["fitness", "mobility"],
            "final_collection": "Workouts",
            "reanalyze": True,
        },
    )
    assert patch_resp.status_code == 200
    updated = patch_resp.json()
    assert updated["user_note"] == "Focus on form cues"
    assert updated["final_collection"] == "Workouts"
    assert updated["user_tags"] == ["fitness", "mobility"]
    assert len(updated["correction_history"]) == 1
    assert updated["correction_history"][0]["version"] == 1

    # Second edit increments version
    patch_resp2 = client.patch(
        f"/posts/{post_id}",
        json={"user_note": "Focus on form cues + warmups"},
    )
    assert patch_resp2.status_code == 200
    assert len(patch_resp2.json()["correction_history"]) == 2
    assert patch_resp2.json()["correction_history"][1]["version"] == 2
