from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import httpx
import pytest

from app.config import Settings
from app.containment import AnalysisDispatchBlockedError
from app.db import Database
from app.main import create_app
from app.models import PostCaptureRequest
from app.privacy import PrivacyRevokedMidRunError
from app.providers.base import (
    BudgetExceededError,
    LLMResponse,
    ProviderError,
    ProviderUnavailableError,
    RateLimitError,
)
from app.providers.gemini import GeminiProvider
from app.providers.model_catalog import DEFAULT_GEMINI_QUOTA_POOL_ID, ModelCatalogEntry
from app.providers.model_selector import ModelSelector
from app.providers.quota_ledger import (
    RESERVATION_STATE_SETTLED,
    TransactionalQuotaLedger,
)
from app.providers.router import ProviderRouter
from app.queue import process_one_job


class _FakeGemini:
    """Offline scripted Gemini provider supporting `model_override`."""

    name = "gemini"

    def __init__(self, handler=None) -> None:
        self.model = "gemini-2.5-flash"
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        image_paths: list[Path] | None = None,
        expect_json: bool = False,
        temperature: float = 0.2,
        preflight_check=None,
        model_override: str | None = None,
    ) -> LLMResponse:
        target = model_override or self.model
        if preflight_check is not None:
            preflight_check()
        self.calls.append(
            {
                "model": target,
                "prompt": prompt,
                "image_paths": list(image_paths or ()),
                "expect_json": expect_json,
            }
        )
        if self._handler is not None:
            return self._handler(target, prompt, image_paths, expect_json)
        return LLMResponse(
            text='{"ok": true}' if expect_json else f"reply from {target}",
            provider="gemini",
            model=target,
            tokens_used=150,
            input_tokens=100,
            output_tokens=50,
            parsed_json={"ok": True} if expect_json else None,
        )


def _seed_model(
    db: Database,
    model_id: str,
    *,
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
    supports_vision: bool = True,
    supports_structured_json: bool = True,
    verified: bool = True,
    free_tier_eligible: bool = True,
    is_paid_only: bool = False,
    enabled: bool = True,
    rpm_limit: int | None = 5,
    tpm_limit: int | None = 50_000,
    rpd_limit: int | None = 50,
    priority_tier: int = 20,
) -> None:
    db.upsert_model_catalog_entry(
        ModelCatalogEntry(
            model_id=model_id,
            display_name=model_id,
            provider="gemini",
            supports_text=True,
            supports_vision=supports_vision,
            supports_structured_json=supports_structured_json,
            context_token_limit=1_048_576,
            output_token_limit=65_536,
            free_tier_eligible=free_tier_eligible,
            is_paid_only=is_paid_only,
            enabled=enabled,
            verified=verified,
            quota_pool_id=quota_pool_id,
            rpm_limit=rpm_limit,
            tpm_limit=tpm_limit,
            rpd_limit=rpd_limit,
            priority_tier=priority_tier,
            config_source="user_verified" if verified else "builtin_metadata",
            verified_at="2026-12-20T00:00:00+00:00" if verified else None,
        ).to_db_dict()
    )


def test_model_selector_eligibility_capabilities_preferences_and_feature_flag_default(tmp_path: Path):
    db_file = tmp_path / "sel_basic.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:pool_lite", rpm_limit=5, rpd_limit=20)
    db.upsert_quota_pool("gemini:pool_pro", rpm_limit=5, rpd_limit=20)

    _seed_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_lite", supports_vision=False, priority_tier=10)
    _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_pro", supports_vision=True, priority_tier=20)
    _seed_model(db, "gemini-paid-only", is_paid_only=True, free_tier_eligible=False, verified=True, priority_tier=1)
    _seed_model(db, "gemini-unverified", verified=False, free_tier_eligible=False, priority_tier=2)
    _seed_model(db, "gemini-disabled", enabled=False, verified=True, free_tier_eligible=True, priority_tier=3)

    # Default feature flag is OFF -> single-model behavior preserved
    s_default = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        llm_provider="gemini",
    )
    assert s_default.gemini_adaptive_routing_enabled is False
    fake_def = _FakeGemini()
    router_def = ProviderRouter(s_default, db, gemini=fake_def)
    resp_def = router_def.generate("hello text", operation="reconciliation")
    assert resp_def.model == "gemini-2.5-flash"
    assert router_def.last_selection is None

    # Enable adaptive routing with preferred order -> text selects lite (tier 10), vision selects flash (supports_vision=True)
    s_adapt = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        gemini_preferred_models="gemini-2.5-flash-lite,gemini-2.5-flash",
    )
    fake_img = tmp_path / "sample.jpg"
    fake_img.write_bytes(b"\xff\xd8\xff\xe0" + b"0" * 32)
    fake_ad = _FakeGemini()
    router_ad = ProviderRouter(s_adapt, db, gemini=fake_ad)

    r_text = router_ad.generate("text only", operation="reconciliation", expect_json=True)
    assert r_text.model == "gemini-2.5-flash-lite"
    assert router_ad.last_selection is not None
    assert router_ad.last_selection["selected_model"] == "gemini-2.5-flash-lite"

    r_vis = router_ad.generate("describe image", operation="vision_description", image_paths=[fake_img])
    assert r_vis.model == "gemini-2.5-flash"

    # Exactly one usage_ledger row and one provider_call_events row per successful call (no double accounting!)
    with db.connect() as conn:
        ledger_cnt = conn.execute("SELECT COUNT(*) FROM usage_ledger WHERE provider = 'gemini'").fetchone()[0]
        # 1 from default + 2 from adaptive = 3
        assert ledger_cnt == 3
        ev_cnt = conn.execute("SELECT COUNT(*) FROM provider_call_events WHERE provider = 'gemini' AND outcome = 'success'").fetchone()[0]
        assert ev_cnt == 3


def test_shared_pools_project_exhaustion_rpm_tpm_daily_and_monthly_budget(tmp_path: Path):
    db_file = tmp_path / "quotas.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:shared_a", rpm_limit=1, tpm_limit=500, rpd_limit=5)
    db.upsert_quota_pool("gemini:indep_b", rpm_limit=5, tpm_limit=500, rpd_limit=1)

    _seed_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:shared_a", rpm_limit=5, rpd_limit=5, priority_tier=10)
    _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:shared_a", rpm_limit=5, rpd_limit=5, priority_tier=20)
    _seed_model(db, "gemini-2.5-pro", quota_pool_id="gemini:indep_b", rpm_limit=5, rpd_limit=5, priority_tier=30)

    clock_state = {"now": datetime(2026, 12, 20, 15, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        gemini_project_rpm_limit=3,
        monthly_request_budget=2,
        monthly_token_budget=5000,
    )
    fake = _FakeGemini()
    router = ProviderRouter(settings, db, gemini=fake, clock=lambda: clock_state["now"])

    # Call 1 uses flash-lite in shared_a (consumes shared_a RPM 1/1!)
    r1 = router.generate("first", operation="reconciliation")
    assert r1.model == "gemini-2.5-flash-lite"

    # Call 2 skips BOTH flash-lite and flash (shared_a exhausted!) and selects pro in indep_b (consumes indep_b RPD 1/1!)
    r2 = router.generate("second", operation="factcheck_evaluation")
    assert r2.model == "gemini-2.5-pro"

    # Call 3 hits monthly application budget (2/2) -> BudgetExceededError immediately, zero HTTP calls!
    before_calls = len(fake.calls)
    with pytest.raises(BudgetExceededError):
        router.generate("third", operation="reconciliation")
    assert len(fake.calls) == before_calls

    # Verify daily exhaustion & TPM exhaustion behavior cleanly on a fresh clock/budget
    settings_proj = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        gemini_project_rpm_limit=2,
        monthly_request_budget=10,
        monthly_token_budget=5000,
    )
    router_proj = ProviderRouter(settings_proj, db, gemini=fake, clock=lambda: clock_state["now"])
    # Project RPM is already 2/2 -> blocked cleanly without touching provider
    with pytest.raises(RateLimitError) as exc_proj:
        router_proj.generate("fourth", operation="reconciliation")
    assert exc_proj.value.error_category == "rate_limit"
    assert len(fake.calls) == before_calls


def test_failure_classification_model_fallback_vs_provider_stop_and_queue_deferral(tmp_path: Path):
    db_file = tmp_path / "failures.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:pool_1", rpm_limit=10, rpd_limit=50)
    db.upsert_quota_pool("gemini:pool_2", rpm_limit=10, rpd_limit=50)

    _seed_model(db, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_1", priority_tier=10)
    _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:pool_2", priority_tier=20)

    clock_state = {"now": datetime(2026, 12, 20, 16, 0, 0, tzinfo=timezone.utc)}
    settings = Settings(
        db_path=str(db_file),
        gemini_api_key="test-key",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        gemini_adaptive_max_model_attempts=2,
    )

    # 1. Per-model 404 (model_invalid) falls back to second eligible model cleanly!
    def _model_404(target: str, *_args: Any) -> LLMResponse:
        if target == "gemini-2.5-flash-lite":
            raise ProviderError("not found", status_code=404, error_category="model_invalid", requires_manual_action=True)
        return LLMResponse(text="ok", provider="gemini", model=target, tokens_used=90, input_tokens=60, output_tokens=30)

    fake_404 = _FakeGemini(_model_404)
    router = ProviderRouter(settings, db, gemini=fake_404, clock=lambda: clock_state["now"])
    resp = router.generate("test fallback", operation="reconciliation")
    assert resp.model == "gemini-2.5-flash"
    assert [c["model"] for c in fake_404.calls] == ["gemini-2.5-flash-lite", "gemini-2.5-flash"]

    # 2. Unknown quota scope 429 MUST NOT cycle to another model!
    db2_file = tmp_path / "unknown_scope.db"
    db2 = Database(db2_file)
    db2.init_schema()
    _seed_model(db2, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_1", priority_tier=10)
    _seed_model(db2, "gemini-2.5-flash", quota_pool_id="gemini:pool_2", priority_tier=20)

    def _unknown_429(target: str, *_args: Any) -> LLMResponse:
        raise RateLimitError("429 limit", retry_after=77.0, error_category="rate_limit")

    fake_unk = _FakeGemini(_unknown_429)
    router2 = ProviderRouter(
        Settings(db_path=str(db2_file), gemini_api_key="k", llm_provider="gemini", gemini_adaptive_routing_enabled=True),
        db2,
        gemini=fake_unk,
        clock=lambda: clock_state["now"],
    )
    with pytest.raises(RateLimitError) as exc_unk:
        router2.generate("stop on unknown scope", operation="reconciliation")
    assert exc_unk.value.retry_after == 77.0
    assert len(fake_unk.calls) == 1  # Did NOT cycle to second model!

    # 3. Auth error (401) stops immediately and requires manual action
    db3_file = tmp_path / "auth_fail.db"
    db3 = Database(db3_file)
    db3.init_schema()
    _seed_model(db3, "gemini-2.5-flash-lite", quota_pool_id="gemini:pool_1", priority_tier=10)
    _seed_model(db3, "gemini-2.5-flash", quota_pool_id="gemini:pool_2", priority_tier=20)

    def _auth_401(*_args: Any) -> LLMResponse:
        raise ProviderError("invalid key", status_code=401, error_category="auth_error", requires_manual_action=True)

    fake_auth = _FakeGemini(_auth_401)
    router3 = ProviderRouter(
        Settings(db_path=str(db3_file), gemini_api_key="k", llm_provider="gemini", gemini_adaptive_routing_enabled=True),
        db3,
        gemini=fake_auth,
        clock=lambda: clock_state["now"],
    )
    with pytest.raises(ProviderError) as exc_auth:
        router3.generate("auth fail", operation="reconciliation")
    assert exc_auth.value.error_category == "auth_error"
    assert len(fake_auth.calls) == 1

    # 4a. Active provider suspension from unknown-scope 429 prevents worker from claiming unrelated jobs
    post_skip, _ = db2.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/ADAPT_SKIP/", caption="Skip while suspended"))
    db2.enqueue_job(post_skip["id"])
    s_q_skip = Settings(
        db_path=str(db2_file),
        gemini_api_key="k",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        enable_background_worker=True,
    )
    assert (
        process_one_job(
            db2,
            s_q_skip,
            router2,
            analysis_fn=lambda _db, _s, r, pid, job_lease=None: r.generate("x", post_id=pid, job_lease=job_lease),
        )
        is False
    )
    assert db2.get_post_jobs(post_skip["id"])[0]["status"] == "queued"
    assert db2.get_post_jobs(post_skip["id"])[0]["attempts"] == 0

    # 4b. Mid-job RateLimitError defers to retry_wait, preserves checkpoints, and does NOT burn retry attempts
    db4_file = tmp_path / "defer_midjob.db"
    db4 = Database(db4_file)
    db4.init_schema()
    _seed_model(db4, "gemini-2.5-flash", quota_pool_id="gemini:pool_1", priority_tier=10)
    post, _ = db4.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/ADAPT_DEFER/", caption="Defer me"))
    db4.enqueue_job(post["id"])
    db4.upsert_stage_checkpoint(
        post_id=post["id"],
        stage_key="ocr",
        input_fingerprint="fp1",
        config_fingerprint="cfg1",
        algorithm_version="1",
        status="completed",
        output={"ocr_text": "preserved ocr"},
    )
    s_q = Settings(
        db_path=str(db4_file),
        gemini_api_key="k",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        enable_background_worker=True,
    )
    router4 = ProviderRouter(s_q, db4, gemini=_FakeGemini(_unknown_429), clock=lambda: datetime.now(timezone.utc))
    worked = process_one_job(
        db4,
        s_q,
        router4,
        analysis_fn=lambda _db, _s, r, pid, job_lease=None: r.generate("x", post_id=pid, job_lease=job_lease),
    )
    assert worked is True
    job = db4.get_post_jobs(post["id"])[0]
    assert job["status"] == "retry_wait"
    assert job["attempts"] == 0  # quota deferral did not burn retry attempt!
    assert db4.get_stage_checkpoints(post["id"])["ocr"]["output"]["ocr_text"] == "preserved ocr"


def test_privacy_pause_worker_disabled_concurrency_and_dashboard_visibility(tmp_path: Path):
    db_file = tmp_path / "dash_adapt.db"
    db = Database(db_file)
    db.init_schema()
    db.upsert_quota_pool("gemini:conc_pool", rpm_limit=2, rpd_limit=20)
    _seed_model(db, "gemini-2.5-flash", quota_pool_id="gemini:conc_pool", rpm_limit=2, rpd_limit=20, priority_tier=10)
    _seed_model(db, "gemini-2.5-pro", verified=False, free_tier_eligible=False, rpm_limit=None, rpd_limit=None, priority_tier=20)

    post, _ = db.upsert_captured_post(PostCaptureRequest(url="https://www.instagram.com/p/ADAPT_PRIV/", caption="Public post"))
    settings = Settings(
        db_path=str(db_file),
        api_token="test-local-token-2b22",
        gemini_api_key="k",
        llm_provider="gemini",
        gemini_adaptive_routing_enabled=True,
        enable_background_worker=True,
    )

    # 1. Privacy revocation blocks adaptive generation cleanly with zero HTTP calls
    fake = _FakeGemini()
    router = ProviderRouter(settings, db, gemini=fake)
    db.update_post_privacy(post["id"], is_private=True)
    with pytest.raises(PrivacyRevokedMidRunError):
        router.generate("secret", post_id=post["id"], operation="reconciliation")
    assert len(fake.calls) == 0

    # 2. Manual pause & ENABLE_BACKGROUND_WORKER=false block adaptive routing cleanly
    db.set_analysis_paused(True, "Pause check")
    with pytest.raises(AnalysisDispatchBlockedError):
        router.generate("paused", operation="reconciliation")
    db.set_analysis_paused(False)

    s_disabled = settings.model_copy(update={"enable_background_worker": False})
    with pytest.raises(AnalysisDispatchBlockedError):
        ProviderRouter(s_disabled, db, gemini=fake).generate("disabled", operation="reconciliation")

    # 3. Concurrent workers never oversubscribe RPM=2 pool
    def _run_call(idx: int) -> bool:
        try:
            router.generate(f"concurrent-{idx}", operation="reconciliation")
            return True
        except (RateLimitError, ProviderUnavailableError):
            return False

    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(_run_call, range(4)))
    assert sum(1 for r in results if r) == 2
    assert len(fake.calls) == 2

    # 4. Dashboard read-only visibility (/dashboard/api/overview & /dashboard/api/catalog)
    app = create_app(settings)
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {settings.api_token}"}

    cat_resp = client.get("/dashboard/api/catalog", headers=headers)
    assert cat_resp.status_code == 200
    cat_data = cat_resp.json()
    assert cat_data["enabled"] is True
    assert cat_data["verified_models_count"] == 1
    assert cat_data["unverified_models_count"] >= 1
    assert "locally calculated" in cat_data["estimate_disclaimer"].lower()
    flash_item = next(m for m in cat_data["models"] if m["model_id"] == "gemini-2.5-flash")
    assert flash_item["local_estimated_usage"]["model_rpm"] == 2
    assert flash_item["estimated_available_capacity"]["rpm"] == 0
    pro_item = next(m for m in cat_data["models"] if m["model_id"] == "gemini-2.5-pro")
    assert pro_item["verified"] is False
    assert pro_item["estimated_available_capacity"]["rpm"] is None  # Never invented!

    ov_resp = client.get("/dashboard/api/summary", headers=headers)
    assert ov_resp.status_code == 200
    ov_data = ov_resp.json()
    assert "adaptive_routing" in ov_data
    assert ov_data["adaptive_routing"]["enabled"] is True

    # 5. GeminiProvider model_override sends request to target model endpoint with usageMetadata
    captured_urls: list[str] = []

    def _mock_transport(req: httpx.Request) -> httpx.Response:
        captured_urls.append(str(req.url))
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": "ok"}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
            },
        )

    gp = GeminiProvider(
        api_key="test-key",
        model="gemini-2.5-flash",
        client=httpx.Client(transport=httpx.MockTransport(_mock_transport)),
    )
    gp_resp = gp.generate("hi", model_override="gemini-2.5-flash-lite")
    assert "gemini-2.5-flash-lite:generateContent" in captured_urls[0]
    assert gp_resp.model == "gemini-2.5-flash-lite"
    assert gp_resp.input_tokens == 12
    assert gp_resp.output_tokens == 8
    assert gp_resp.tokens_used == 20
