"""Application configuration loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "127.0.0.1"
    port: int = 8765
    log_level: str = "INFO"
    debug_mode: bool = False
    local_only_mode: bool = False

    api_token: str = ""
    allowed_origins: list[str] = Field(default_factory=list)

    db_path: str = str(BACKEND_DIR / "data" / "saved_posts.db")
    media_cache_dir: str = str(BACKEND_DIR / "data" / "media_cache")
    debug_output_dir: str = str(BACKEND_DIR / "data" / "debug_output")
    trusted_local_media_roots: list[str] = Field(default_factory=lambda: [str(BACKEND_DIR / "fixtures")])

    media_download_timeout_seconds: float = 20.0
    media_max_download_bytes: int = 50 * 1024 * 1024  # 50 MB
    media_max_redirects: int = 5
    media_allowed_host_suffixes: list[str] = Field(
        default_factory=lambda: [
            "cdninstagram.com",
            "fbcdn.net",
            "instagram.com",
        ]
    )

    @field_validator("media_allowed_host_suffixes")
    @classmethod
    def _validate_media_host_suffixes(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip().lower().lstrip(".").rstrip(".") for s in value if s and s.strip()]
        if not cleaned:
            raise ValueError("media_allowed_host_suffixes cannot be empty (fail-closed CDN allowlist required).")
        return cleaned

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    # Optional user-entered Google AI Studio ceilings for observability/enforcement (never invented automatically)
    gemini_rpm_limit: int | None = None
    gemini_tpm_limit: int | None = None
    gemini_rpd_limit: int | None = None
    gemini_project_scope: str = "default"
    gemini_project_rpm_limit: int | None = None
    gemini_project_tpm_limit: int | None = None
    gemini_project_rpd_limit: int | None = None
    gemini_quota_reset_timezone: str = "America/Los_Angeles"
    gemini_model_catalog_json: str = ""
    gemini_allow_paid_models: bool = False
    gemini_allow_unknown_quota_dispatch: bool = False
    gemini_unknown_quota_max_inflight: int = 1
    gemini_default_output_token_allowance: int = 256
    gemini_adaptive_routing_enabled: bool = False
    gemini_adaptive_max_model_attempts: int = 3
    gemini_preferred_models: str = ""
    quota_reservation_ttl_seconds: float = 120.0

    @field_validator(
        "gemini_rpm_limit",
        "gemini_tpm_limit",
        "gemini_rpd_limit",
        "gemini_project_rpm_limit",
        "gemini_project_tpm_limit",
        "gemini_project_rpd_limit",
        mode="before",
    )
    @classmethod
    def _empty_limit_to_none(cls, value: object) -> int | None:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        if isinstance(value, bool):
            raise ValueError("Quota ceiling cannot be a boolean; provide a positive integer.")
        if isinstance(value, float):
            raise ValueError("Quota ceiling must be a positive integer, not a float.")
        try:
            parsed = int(value) if isinstance(value, int) else int(str(value).strip(), 10)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid positive integer quota ceiling: {value!r}") from exc
        if parsed <= 0:
            raise ValueError(f"Quota ceiling must be > 0, got {parsed}.")
        return parsed

    @field_validator(
        "gemini_allow_paid_models",
        "gemini_allow_unknown_quota_dispatch",
        "gemini_adaptive_routing_enabled",
        mode="before",
    )
    @classmethod
    def _strict_bool_flags(cls, value: object) -> bool:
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
        raise ValueError(f"Invalid boolean flag value: {value!r}")

    @field_validator("gemini_project_scope")
    @classmethod
    def _validate_project_scope(cls, value: str) -> str:
        clean = (value or "").strip()
        if not clean:
            raise ValueError("gemini_project_scope cannot be empty.")
        return clean

    @field_validator("gemini_unknown_quota_max_inflight", "gemini_adaptive_max_model_attempts", mode="before")
    @classmethod
    def _validate_unknown_inflight(cls, value: object) -> int:
        if isinstance(value, bool) or isinstance(value, float):
            raise ValueError("gemini_unknown_quota_max_inflight must be a positive integer.")
        parsed = int(value) if isinstance(value, int) else int(str(value).strip(), 10)
        if parsed <= 0:
            raise ValueError("gemini_unknown_quota_max_inflight must be > 0.")
        return parsed

    @field_validator("gemini_default_output_token_allowance", mode="before")
    @classmethod
    def _validate_output_allowance(cls, value: object) -> int:
        if isinstance(value, bool) or isinstance(value, float):
            raise ValueError("gemini_default_output_token_allowance must be a non-negative integer.")
        parsed = int(value) if isinstance(value, int) else int(str(value).strip(), 10)
        if parsed < 0:
            raise ValueError("gemini_default_output_token_allowance must be >= 0.")
        return parsed

    # Privacy controls for outbound cloud LLM & web-search calls
    cloud_share_personal_annotations: bool = False
    cloud_share_identifying_metadata: bool = False
    cloud_redact_inline_identifiers: bool = True
    cloud_max_comments: int = 3
    cloud_max_comment_chars: int = 200
    cloud_allow_media_upload: bool = True

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5vl:7b"
    ollama_text_model: str = "qwen2.5:7b"
    ollama_fallback_enabled: bool = False

    # gemini (default) | auto | ollama | mock
    llm_provider: str = "gemini"

    @property
    def ollama_enabled(self) -> bool:
        mode = self.llm_provider.lower().strip()
        return mode == "ollama" or (mode == "auto" and self.ollama_fallback_enabled)

    confidence_threshold: float = 0.55
    max_similar_posts: int = 5
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_backend: str = "auto"  # auto | sentence_transformers | hash
    monthly_token_budget: int = 1_000_000
    monthly_request_budget: int = 1500
    daily_move_cap: int = 25

    ocr_engine: str = "auto"
    whisper_model: str = "tiny"
    whisper_device: str = "cpu"
    frame_sample_min: int = 3
    frame_sample_max: int = 10

    queue_poll_interval_seconds: float = 2.0
    queue_max_retries: int = 5
    queue_base_backoff_seconds: float = 5.0
    enable_background_worker: bool = True

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        if not p.is_absolute():
            p = (BACKEND_DIR / p).resolve()
        return p


def get_settings() -> Settings:
    return Settings()
