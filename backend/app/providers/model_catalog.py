"""Offline configurable Gemini model catalog with fail-closed eligibility and strict config validation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
import re
from typing import Any, Iterable, Sequence

from app.config import Settings

DEFAULT_GEMINI_QUOTA_POOL_ID = "gemini:default_project_pool"
_VALID_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9:._-]{0,127}$")
_ALLOWED_PROVIDERS = frozenset({"gemini"})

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


def parse_strict_bool(value: Any, *, field_name: str, default: bool | None = None) -> bool:
    """Strictly parses booleans so malformed strings like 'false' or 'maybe' never silently become True."""
    if value is None:
        if default is not None:
            return default
        raise ValueError(f"Field '{field_name}' cannot be null.")
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"Invalid boolean for '{field_name}': {value!r}")


def parse_strict_positive_int(value: Any, *, field_name: str, allow_none: bool = True) -> int | None:
    """Strictly parses positive integers, rejecting booleans, floats, zero, and negative numbers."""
    if value is None or (isinstance(value, str) and not value.strip()):
        if allow_none:
            return None
        raise ValueError(f"Field '{field_name}' requires a positive integer.")
    if isinstance(value, bool):
        raise ValueError(f"Field '{field_name}' cannot be a boolean.")
    if isinstance(value, float):
        raise ValueError(f"Field '{field_name}' must be a positive integer, not float.")
    try:
        parsed = int(value) if isinstance(value, int) else int(str(value).strip(), 10)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid positive integer for '{field_name}': {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"Field '{field_name}' must be > 0, got {parsed}.")
    return parsed


def parse_strict_provider(value: Any) -> str:
    clean = str(value if value is not None else "gemini").strip().lower()
    if clean not in _ALLOWED_PROVIDERS:
        raise ValueError(f"Unsupported catalog provider identifier: {value!r}")
    return clean


def parse_strict_pool_id(value: Any) -> str:
    clean = str(value if value is not None else DEFAULT_GEMINI_QUOTA_POOL_ID).strip()
    if not clean or not _VALID_ID_RE.fullmatch(clean):
        raise ValueError(f"Invalid quota_pool_id identifier: {value!r}")
    return clean


def parse_strict_operations(ops_raw: Any, *, supports_vision: bool) -> tuple[str, ...]:
    if ops_raw is None:
        return STANDARD_MULTIMODAL_OPERATIONS if supports_vision else STANDARD_TEXT_OPERATIONS
    if not isinstance(ops_raw, (list, tuple)):
        raise ValueError("supported_operations must be a list of non-empty operation names.")
    ops: list[str] = []
    for item in ops_raw:
        if not isinstance(item, str) or not item.strip() or not _VALID_ID_RE.fullmatch(item.strip()):
            raise ValueError(f"Invalid operation name in supported_operations: {item!r}")
        ops.append(item.strip())
    if not ops:
        raise ValueError("supported_operations cannot be empty.")
    return tuple(ops)


def strictest_limit(*values: int | None) -> int | None:
    """Returns the minimum non-None limit across model, pool, project, and application ceilings."""
    non_null = [int(v) for v in values if v is not None]
    return min(non_null) if non_null else None


@dataclass(frozen=True)
class ModelCatalogEntry:
    """
    Configured model metadata & eligibility record.
    Built-in metadata starts unverified (`verified=False`, `free_tier_eligible=False`,
    `verified_at=None`) and discovery metadata alone never confers free-tier eligibility.
    """

    model_id: str
    display_name: str
    provider: str = "gemini"
    supports_text: bool = True
    supports_vision: bool = False
    supports_structured_json: bool = True
    supported_operations: tuple[str, ...] | None = None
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
    config_source: str = "builtin_metadata"
    verified_at: str | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.supported_operations is None:
            default_ops = STANDARD_MULTIMODAL_OPERATIONS if self.supports_vision else STANDARD_TEXT_OPERATIONS
            object.__setattr__(self, "supported_operations", default_ops)

    @property
    def has_known_quota_ceiling(self) -> bool:
        return any(v is not None for v in (self.rpm_limit, self.tpm_limit, self.rpd_limit))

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
        if not isinstance(raw, dict):
            raise ValueError("ModelCatalogEntry mapping must be a dict.")
        model_id = str(raw.get("model_id") or "").strip()
        if not model_id or not _VALID_ID_RE.fullmatch(model_id):
            raise ValueError(f"Invalid or empty model_id: {raw.get('model_id')!r}")

        provider = parse_strict_provider(raw.get("provider", "gemini"))
        supports_text = parse_strict_bool(raw.get("supports_text"), field_name="supports_text", default=True)
        supports_vision = parse_strict_bool(raw.get("supports_vision"), field_name="supports_vision", default=False)
        supports_json = parse_strict_bool(
            raw.get("supports_structured_json"), field_name="supports_structured_json", default=True
        )
        ops = parse_strict_operations(raw.get("supported_operations"), supports_vision=supports_vision)

        free_tier_eligible = parse_strict_bool(
            raw.get("free_tier_eligible"), field_name="free_tier_eligible", default=False
        )
        is_paid_only = parse_strict_bool(raw.get("is_paid_only"), field_name="is_paid_only", default=False)
        enabled = parse_strict_bool(raw.get("enabled"), field_name="enabled", default=True)
        verified = parse_strict_bool(raw.get("verified"), field_name="verified", default=False)
        if is_paid_only and free_tier_eligible:
            raise ValueError(f"Model '{model_id}' cannot be both is_paid_only=True and free_tier_eligible=True.")

        quota_pool_id = parse_strict_pool_id(raw.get("quota_pool_id", DEFAULT_GEMINI_QUOTA_POOL_ID))

        ctx_lim = parse_strict_positive_int(raw.get("context_token_limit"), field_name="context_token_limit")
        out_lim = parse_strict_positive_int(raw.get("output_token_limit"), field_name="output_token_limit")
        rpm_lim = parse_strict_positive_int(raw.get("rpm_limit"), field_name="rpm_limit")
        tpm_lim = parse_strict_positive_int(raw.get("tpm_limit"), field_name="tpm_limit")
        rpd_lim = parse_strict_positive_int(raw.get("rpd_limit"), field_name="rpd_limit")
        prio_raw = raw.get("priority_tier", 100)
        if isinstance(prio_raw, bool) or isinstance(prio_raw, float):
            raise ValueError(f"Invalid priority_tier: {prio_raw!r}")
        prio = int(prio_raw) if isinstance(prio_raw, int) else int(str(prio_raw).strip(), 10)
        if prio < 0:
            raise ValueError(f"priority_tier must be >= 0, got {prio}.")

        src = str(raw.get("config_source") or default_source).strip() or default_source
        if src == "discovery_unverified" and (verified or free_tier_eligible):
            raise ValueError("Discovery metadata cannot mark a model verified or free_tier_eligible.")

        ver_at = str(raw["verified_at"]).strip() if raw.get("verified_at") else None
        return cls(
            model_id=model_id,
            display_name=str(raw.get("display_name") or model_id).strip(),
            provider=provider,
            supports_text=supports_text,
            supports_vision=supports_vision,
            supports_structured_json=supports_json,
            supported_operations=ops,
            context_token_limit=ctx_lim,
            output_token_limit=out_lim,
            free_tier_eligible=free_tier_eligible,
            is_paid_only=is_paid_only,
            enabled=enabled,
            verified=verified,
            quota_pool_id=quota_pool_id,
            rpm_limit=rpm_lim,
            tpm_limit=tpm_lim,
            rpd_limit=rpd_lim,
            priority_tier=prio,
            config_source=src,
            verified_at=ver_at,
            notes=str(raw.get("notes") or "").strip(),
        )


# Built-in baseline known model metadata ONLY:
# Project-specific free-tier verification (`verified`, `free_tier_eligible`) and timestamps
# MUST come from explicit verified configuration; built-ins default to unverified & ineligible
# for automatic selection until explicitly verified by the user.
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
        free_tier_eligible=False,
        is_paid_only=False,
        enabled=True,
        verified=False,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=10,
        config_source="builtin_metadata",
        verified_at=None,
        notes="Known model metadata only; requires explicit project verification and quota limits before automatic selection.",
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
        free_tier_eligible=False,
        is_paid_only=False,
        enabled=True,
        verified=False,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=20,
        config_source="builtin_metadata",
        verified_at=None,
        notes="Known model metadata only; requires explicit project verification and quota limits before automatic selection.",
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
        free_tier_eligible=False,
        is_paid_only=False,
        enabled=True,
        verified=False,
        quota_pool_id=DEFAULT_GEMINI_QUOTA_POOL_ID,
        priority_tier=30,
        config_source="builtin_metadata",
        verified_at=None,
        notes="Known model metadata only; requires explicit project verification and quota limits before automatic selection.",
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
    Always sets `free_tier_eligible=False`, `verified=False`, and `verified_at=None`.
    """
    clean_id = model_id.strip()
    if not clean_id or not _VALID_ID_RE.fullmatch(clean_id):
        raise ValueError(f"Invalid model_id: {model_id!r}")
    return ModelCatalogEntry(
        model_id=clean_id,
        display_name=(display_name or clean_id).strip(),
        provider="gemini",
        supports_text=True,
        supports_vision=parse_strict_bool(supports_vision, field_name="supports_vision"),
        supports_structured_json=True,
        supported_operations=STANDARD_MULTIMODAL_OPERATIONS if supports_vision else STANDARD_TEXT_OPERATIONS,
        context_token_limit=parse_strict_positive_int(context_token_limit, field_name="context_token_limit"),
        output_token_limit=parse_strict_positive_int(output_token_limit, field_name="output_token_limit"),
        free_tier_eligible=False,
        is_paid_only=False,
        enabled=True,
        verified=False,
        quota_pool_id=parse_strict_pool_id(quota_pool_id),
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
      1. Built-in known model metadata (unverified by default).
      2. Optional SQLite `model_catalog` rows.
      3. Optional `settings.gemini_model_catalog_json` overrides.
    Applies the STRICTEST applicable ceiling (`min()`) across model, project, and application limits.
    """
    catalog: dict[str, ModelCatalogEntry] = {e.model_id: e for e in BUILTIN_GEMINI_MODEL_CATALOG}

    for row in db_entries or ():
        entry = ModelCatalogEntry.from_mapping(row, default_source=str(row.get("config_source") or "sqlite_catalog"))
        catalog[entry.model_id] = entry

    if settings is not None and (settings.gemini_model_catalog_json or "").strip():
        try:
            parsed = json.loads(settings.gemini_model_catalog_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed GEMINI_MODEL_CATALOG_JSON: {exc}") from exc
        if not isinstance(parsed, list):
            raise ValueError("GEMINI_MODEL_CATALOG_JSON must be a JSON list of model catalog objects.")
        for item in parsed:
            if not isinstance(item, dict):
                raise ValueError("Each item in GEMINI_MODEL_CATALOG_JSON must be a JSON object.")
            entry = ModelCatalogEntry.from_mapping(item, default_source="settings_env")
            catalog[entry.model_id] = entry

    if settings is not None:
        for mid, entry in list(catalog.items()):
            if entry.provider != "gemini":
                continue
            eff_rpm = strictest_limit(entry.rpm_limit, settings.gemini_project_rpm_limit, settings.gemini_rpm_limit)
            eff_tpm = strictest_limit(entry.tpm_limit, settings.gemini_project_tpm_limit, settings.gemini_tpm_limit)
            eff_rpd = strictest_limit(entry.rpd_limit, settings.gemini_project_rpd_limit, settings.gemini_rpd_limit)
            if (eff_rpm, eff_tpm, eff_rpd) != (entry.rpm_limit, entry.tpm_limit, entry.rpd_limit):
                catalog[mid] = replace(entry, rpm_limit=eff_rpm, tpm_limit=eff_tpm, rpd_limit=eff_rpd)

    return catalog


def is_model_eligible(
    entry: ModelCatalogEntry | None,
    *,
    operation: str = "llm_call",
    requires_vision: bool = False,
    requires_json: bool = False,
    estimated_input_tokens: int = 0,
    allow_paid_models: bool = False,
    require_known_limits: bool = False,
    allow_unknown_limits: bool = True,
) -> tuple[bool, str | None]:
    """
    Fail-closed eligibility check returning `(is_eligible, rejection_reason)`.
    Paid models are ALWAYS blocked when `allow_paid_models=False`.
    Unknown/unverified models and unknown-quota models (unless explicitly permitted) are rejected.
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
    if require_known_limits and not allow_unknown_limits and not entry.has_known_quota_ceiling:
        return False, "unknown_quota_limits"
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
    require_known_limits: bool = True,
    allow_unknown_limits: bool = False,
) -> list[ModelCatalogEntry]:
    """
    Filters and deterministically ranks eligible candidates BEFORE reservation so only
    a single selected candidate is reserved atomically.
    Defaults to rejecting unknown-quota models for automatic candidate selection.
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
            require_known_limits=require_known_limits,
            allow_unknown_limits=allow_unknown_limits,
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
