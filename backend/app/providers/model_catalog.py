"""Offline configurable Gemini model catalog with fail-closed free-tier and capability validation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from typing import Any, Iterable, Sequence

from app.config import Settings

DEFAULT_GEMINI_QUOTA_POOL_ID = "gemini:default_project_pool"

STANDARD_TEXT_OPERATIONS: tuple[str, ...] = (
    "llm_call",
    "reconciliation",
    "factcheck_evaluation",
)
STANDARD_MULTIMODAL_OPERATIONS: tuple[str, ...] = (
    "llm_call",
    "vision_description",
    "reconciliation",
    "factcheck_evaluation",
)


@dataclass(frozen=True)
class ModelCatalogEntry:
    """
    Configured model metadata & eligibility record.
    Discovery metadata alone must keep `verified=False` and `free_tier_eligible=False`
    so unknown/unverified/paid models are excluded from automatic selection.
    """

    model_id: str
    display_name: str
    provider: str = "gemini"
    supports_text: bool = True
    supports_vision: bool = False
    supports_structured_json: bool = True
    supported_operations: tuple[str, ...] = STANDARD_TEXT_OPERATIONS
    context_token_limit: int | None = None
    output_token_limit: int | None = None
    free_tier_eligible: bool = False
    is_paid_only: bool = False
    enabled: bool = True
    verified: bool = False
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID
    rpm_limit: int | None = None
    tpm_limit: int | None = None
    rpd_limit: int | None = None
    priority_tier: int = 100
    config_source: str = "builtin_conservative"
    verified_at: str | None = None
    notes: str = ""

    def to_db_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "display_name": self.display_name,
            "provider": self.provider,
            "supports_text": bool(self.supports_text),
            "supports_vision": bool(self.supports_vision),
            "supports_structured_json": bool(self.supports_structured_json),
            "supported_operations": list(self.supported_operations),
            "context_token_limit": self.context_token_limit,
            "output_token_limit": self.output_token_limit,
            "free_tier_eligible": bool(self.free_tier_eligible),
            "is_paid_only": bool(self.is_paid_only),
            "enabled": bool(self.enabled),
            "verified": bool(self.verified),
            "quota_pool_id": self.quota_pool_id,
            "rpm_limit": self.rpm_limit,
            "tpm_limit": self.tpm_limit,
            "rpd_limit": self.rpd_limit,
            "priority_tier": int(self.priority_tier),
            "config_source": self.config_source,
            "verified_at": self.verified_at,
            "notes": self.notes,
        }

    @classmethod
    def from_mapping(cls, raw: dict[str, Any], *, default_source: str = "config") -> ModelCatalogEntry:
        model_id = str(raw.get("model_id") or "").strip()
        if not model_id:
            raise ValueError("ModelCatalogEntry requires a non-empty model_id")
        ops_raw = raw.get("supported_operations")
        if isinstance(ops_raw, (list, tuple)):
            ops = tuple(str(o).strip() for o in ops_raw if str(o).strip())
        else:
            ops = STANDARD_MULTIMODAL_OPERATIONS if bool(raw.get("supports_vision", False)) else STANDARD_TEXT_OPERATIONS

        def _opt_int(val: Any) -> int | None:
            if val is None or (isinstance(val, str) and not val.strip()):
                return None
            return int(val)

        return cls(
            model_id=model_id,
            display_name=str(raw.get("display_name") or model_id).strip(),
            provider=str(raw.get("provider") or "gemini").strip().lower(),
            supports_text=bool(raw.get("supports_text", True)),
            supports_vision=bool(raw.get("supports_vision", False)),
            supports_structured_json=bool(raw.get("supports_structured_json", True)),
            supported_operations=ops,
            context_token_limit=_opt_int(raw.get("context_token_limit")),
            output_token_limit=_opt_int(raw.get("output_token_limit")),
            free_tier_eligible=bool(raw.get("free_tier_eligible", False)),
            is_paid_only=bool(raw.get("is_paid_only", False)),
            enabled=bool(raw.get("enabled", True)),
            verified=bool(raw.get("verified", False)),
            quota_pool_id=str(raw.get("quota_pool_id") or DEFAULT_GEMINI_QUOTA_POOL_ID).strip() or DEFAULT_GEMINI_QUOTA_POOL_ID,
            rpm_limit=_opt_int(raw.get("rpm_limit")),
            tpm_limit=_opt_int(raw.get("tpm_limit")),
            rpd_limit=_opt_int(raw.get("rpd_limit")),
            priority_tier=int(raw.get("priority_tier", 100)),
            config_source=str(raw.get("config_source") or default_source).strip() or default_source,
            verified_at=(str(raw["verified_at"]).strip() if raw.get("verified_at") else None),
            notes=str(raw.get("notes") or "").strip(),
        )


# Built-in verified baseline metadata. Quota ceilings (rpm/tpm/rpd) intentionally remain None
# unless configured explicitly by the user; limits are never invented.
BUILTIN_GEMINI_MODEL_CATALOG: tuple[ModelCatalogEntry, ...] = (
    ModelCatalogEntry(
        model_id="gemini-2.5-flash-lite",
        display_name="Gemini 2.5 Flash-Lite",
        provider="gemini",
        supports_text=True,
        supports_vision=True,
        supports_structured_json=True,
        supported_operations=STANDARD_MULTIMODAL_OPERATIONS,
        context_token_limit=1_048_576,
        output_token_limit=65_536,
        free_tier_eligible=True,
        is_paid_only=False,
        enabled=True,
        verified=True,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=10,
        config_source="builtin_catalog",
        verified_at="2026-12-19T00:00:00+00:00",
        notes="Economical multimodal Gemini model; quota limits must be configured explicitly if enforcing ceilings.",
    ),
    ModelCatalogEntry(
        model_id="gemini-2.5-flash",
        display_name="Gemini 2.5 Flash",
        provider="gemini",
        supports_text=True,
        supports_vision=True,
        supports_structured_json=True,
        supported_operations=STANDARD_MULTIMODAL_OPERATIONS,
        context_token_limit=1_048_576,
        output_token_limit=65_536,
        free_tier_eligible=True,
        is_paid_only=False,
        enabled=True,
        verified=True,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=20,
        config_source="builtin_catalog",
        verified_at="2026-12-19T00:00:00+00:00",
        notes="Balanced multimodal Gemini model sharing default project quota pool unless configured otherwise.",
    ),
    ModelCatalogEntry(
        model_id="gemini-2.5-pro",
        display_name="Gemini 2.5 Pro",
        provider="gemini",
        supports_text=True,
        supports_vision=True,
        supports_structured_json=True,
        supported_operations=STANDARD_MULTIMODAL_OPERATIONS,
        context_token_limit=1_048_576,
        output_token_limit=65_536,
        free_tier_eligible=True,
        is_paid_only=False,
        enabled=True,
        verified=True,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=30,
        config_source="builtin_catalog",
        verified_at="2026-12-19T00:00:00+00:00",
        notes="Higher-capability reasoning model; shares default project quota pool unless configured otherwise.",
    ),
)


def make_unverified_discovered_entry(
    model_id: str,
    *,
    display_name: str | None = None,
    supports_vision: bool = False,
    context_token_limit: int | None = None,
    output_token_limit: int | None = None,
    quota_pool_id: str = DEFAULT_GEMINI_QUOTA_POOL_ID,
) -> ModelCatalogEntry:
    """
    Constructs a catalog entry from discovery metadata ONLY.
    Always sets `free_tier_eligible=False` and `verified=False` so discovery metadata
    alone never marks an unknown or paid model as free-tier eligible.
    """
    return ModelCatalogEntry(
        model_id=model_id.strip(),
        display_name=(display_name or model_id).strip(),
        provider="gemini",
        supports_text=True,
        supports_vision=bool(supports_vision),
        supports_structured_json=True,
        supported_operations=STANDARD_MULTIMODAL_OPERATIONS if supports_vision else STANDARD_TEXT_OPERATIONS,
        context_token_limit=context_token_limit,
        output_token_limit=output_token_limit,
        free_tier_eligible=False,
        is_paid_only=False,
        enabled=True,
        verified=False,
        quota_pool_id=quota_pool_id or DEFAULT_GEMINI_QUOTA_POOL_ID,
        rpm_limit=None,
        tpm_limit=None,
        rpd_limit=None,
        priority_tier=999,
        config_source="discovery_unverified",
        verified_at=None,
        notes="Unverified discovery metadata; excluded from automatic selection until explicitly verified.",
    )


def load_configured_model_catalog(
    settings: Settings | None = None,
    *,
    db_entries: Sequence[dict[str, Any]] | None = None,
) -> dict[str, ModelCatalogEntry]:
    """
    Builds the offline model catalog merging:
      1. Built-in verified baseline entries.
      2. Optional SQLite `model_catalog` rows (when provided).
      3. Optional `settings.gemini_model_catalog_json` overrides.
    Applies user-configured Settings RPM/TPM/RPD ceilings cleanly without inventing quotas.
    """
    catalog: dict[str, ModelCatalogEntry] = {e.model_id: e for e in BUILTIN_GEMINI_MODEL_CATALOG}

    for row in db_entries or ():
        entry = ModelCatalogEntry.from_mapping(row, default_source=str(row.get("config_source") or "sqlite_catalog"))
        catalog[entry.model_id] = entry

    if settings is not None and (settings.gemini_model_catalog_json or "").strip():
        parsed = json.loads(settings.gemini_model_catalog_json)
        if not isinstance(parsed, list):
            raise ValueError("GEMINI_MODEL_CATALOG_JSON must be a JSON list of model catalog objects.")
        for item in parsed:
            if not isinstance(item, dict):
                raise ValueError("Each item in GEMINI_MODEL_CATALOG_JSON must be a JSON object.")
            entry = ModelCatalogEntry.from_mapping(item, default_source="settings_env")
            catalog[entry.model_id] = entry

    if settings is not None:
        # Apply explicit Settings ceilings only where entry does not define a stricter model limit
        for mid, entry in list(catalog.items()):
            if entry.provider != "gemini":
                continue
            rpm = entry.rpm_limit if entry.rpm_limit is not None else settings.gemini_rpm_limit
            tpm = entry.tpm_limit if entry.tpm_limit is not None else settings.gemini_tpm_limit
            rpd = entry.rpd_limit if entry.rpd_limit is not None else settings.gemini_rpd_limit
            if (rpm, tpm, rpd) != (entry.rpm_limit, entry.tpm_limit, entry.rpd_limit):
                catalog[mid] = replace(entry, rpm_limit=rpm, tpm_limit=tpm, rpd_limit=rpd)

    return catalog


def is_model_eligible(
    entry: ModelCatalogEntry | None,
    *,
    operation: str = "llm_call",
    requires_vision: bool = False,
    requires_json: bool = False,
    estimated_input_tokens: int = 0,
    allow_paid_models: bool = False,
) -> tuple[bool, str | None]:
    """
    Fail-closed eligibility check returning `(is_eligible, rejection_reason)`.
    Unknown, unverified, disabled, paid-only, or capability-insufficient models are rejected.
    """
    if entry is None:
        return False, "unknown_model"
    if not entry.enabled:
        return False, "model_disabled"
    if not entry.verified:
        return False, "model_unverified"
    if entry.is_paid_only and not allow_paid_models:
        return False, "paid_model_disallowed"
    if not entry.free_tier_eligible and not allow_paid_models:
        return False, "not_free_tier_eligible"
    if not entry.supports_text and operation != "vision_description":
        return False, "missing_text_capability"
    if requires_vision and not entry.supports_vision:
        return False, "missing_vision_capability"
    if requires_json and not entry.supports_structured_json:
        return False, "missing_json_capability"
    if entry.supported_operations and operation not in entry.supported_operations:
        return False, "unsupported_operation"
    if (
        entry.context_token_limit is not None
        and estimated_input_tokens > 0
        and estimated_input_tokens > entry.context_token_limit
    ):
        return False, "exceeds_context_limit"
    return True, None


def rank_eligible_candidates(
    entries: Iterable[ModelCatalogEntry],
    *,
    operation: str = "llm_call",
    requires_vision: bool = False,
    requires_json: bool = False,
    estimated_input_tokens: int = 0,
    preferred_model_ids: Sequence[str] = (),
    allow_paid_models: bool = False,
) -> list[ModelCatalogEntry]:
    """
    Filters and deterministically ranks eligible candidates BEFORE reservation so only
    a single selected candidate is reserved atomically.
    Never returns unknown, unverified, disabled, or paid-only models by default.
    """
    preferred_rank = {mid: idx for idx, mid in enumerate(preferred_model_ids)}
    eligible: list[ModelCatalogEntry] = []
    for entry in entries:
        ok, _reason = is_model_eligible(
            entry,
            operation=operation,
            requires_vision=requires_vision,
            requires_json=requires_json,
            estimated_input_tokens=estimated_input_tokens,
            allow_paid_models=allow_paid_models,
        )
        if ok:
            eligible.append(entry)

    eligible.sort(
        key=lambda e: (
            0 if e.model_id in preferred_rank else 1,
            preferred_rank.get(e.model_id, 10_000),
            e.priority_tier,
            e.model_id,
        )
    )
    return eligible
