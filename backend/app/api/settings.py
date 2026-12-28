"""Runtime settings API — read current settings and apply safe runtime changes.

Editable settings are applied in-memory at runtime (no restart needed) and
persisted to backend/.env so they survive restarts. Secret-bearing values
(API keys) are never returned or writable through this endpoint.
"""

import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.config.settings import get_settings
from app.services.query_engine import get_runtime_prefs

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/settings", tags=["settings"])

# The .env lives next to the app package (backend/.env)
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


class PublicSettings(BaseModel):
    generation_model: str = Field(description="OpenRouter model used for answers")
    embedding_model: str
    reranker_model: str
    enable_reranker: bool
    enable_voice_input: bool
    enable_voice_output: bool
    low_resource_mode: bool
    api_key_configured: bool
    # Answer style controls (runtime-editable)
    answer_detail: str = Field(default="standard", description="'concise' | 'standard' | 'detailed'")
    show_confidence: bool = True


class SettingsUpdate(BaseModel):
    """Partial update — only provided fields are changed."""

    generation_model: str | None = Field(default=None, min_length=1, max_length=120)
    enable_reranker: bool | None = None
    enable_voice_input: bool | None = None
    enable_voice_output: bool | None = None
    low_resource_mode: bool | None = None
    answer_detail: str | None = Field(default=None, pattern="^(concise|standard|detailed)$")
    show_confidence: bool | None = None


# Which env var each editable field maps to
_ENV_MAP = {
    "generation_model": "API_MODEL",
    "enable_reranker": "ENABLE_RERANKER",
    "enable_voice_input": "ENABLE_VOICE_INPUT",
    "enable_voice_output": "ENABLE_VOICE_OUTPUT",
    "low_resource_mode": "LOW_RESOURCE_MODE",
}


def _read_env_file() -> dict[str, str]:
    values: dict[str, str] = {}
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            values[key.strip()] = val.strip().strip("'\"")
    return values


def _write_env_key(key: str, value: str) -> None:
    """Create-or-update a single KEY=VALUE line in backend/.env."""
    lines: list[str] = []
    if ENV_FILE.exists():
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()

    found = False
    for i, line in enumerate(lines):
        if line.strip().startswith(f"{key}=") and not line.strip().startswith("#"):
            lines[i] = f"{key}={value}"
            found = True
            break
    if not found:
        lines.append(f"{key}={value}")
    ENV_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


@router.get("", response_model=PublicSettings)
async def get_current_settings() -> PublicSettings:
    settings = get_settings()
    return PublicSettings(
        generation_model=settings.api_model,
        embedding_model=settings.embedding_model,
        reranker_model=settings.reranker_model,
        enable_reranker=settings.enable_reranker,
        enable_voice_input=settings.enable_voice_input,
        enable_voice_output=settings.enable_voice_output,
        low_resource_mode=settings.low_resource_mode,
        api_key_configured=bool(settings.api_key.strip()),
        answer_detail=get_runtime_prefs()["answer_detail"],
        show_confidence=get_runtime_prefs()["show_confidence"],
    )


@router.patch("")
async def update_settings(update: SettingsUpdate) -> dict:
    """Apply runtime settings changes. Persists to backend/.env for restarts."""
    settings = get_settings()
    applied: list[str] = []
    env_values = _read_env_file()

    def _to_env_str(v) -> str:
        if isinstance(v, bool):
            return "true" if v else "false"
        return str(v).strip().strip("'\"")

    if update.generation_model is not None:
        model = update.generation_model.strip()
        if not model:
            raise HTTPException(status_code=422, detail="generation_model cannot be empty")
        settings.api_model = model
        _write_env_key("API_MODEL", _to_env_str(model))
        applied.append("generation_model")

    if update.enable_reranker is not None:
        settings.enable_reranker = update.enable_reranker
        _write_env_key("ENABLE_RERANKER", _to_env_str(update.enable_reranker))
        # keep low-resource override coherent when re-enabling
        if update.enable_reranker and settings.low_resource_mode:
            settings.low_resource_mode = False
            _write_env_key("LOW_RESOURCE_MODE", "false")
            applied.append("low_resource_mode(off)")
        applied.append("enable_reranker")

    if update.enable_voice_input is not None:
        settings.enable_voice_input = update.enable_voice_input
        _write_env_key("ENABLE_VOICE_INPUT", _to_env_str(update.enable_voice_input))
        applied.append("enable_voice_input")

    if update.enable_voice_output is not None:
        settings.enable_voice_output = update.enable_voice_output
        _write_env_key("ENABLE_VOICE_OUTPUT", _to_env_str(update.enable_voice_output))
        applied.append("enable_voice_output")

    if update.low_resource_mode is not None:
        settings.low_resource_mode = update.low_resource_mode
        _write_env_key("LOW_RESOURCE_MODE", _to_env_str(update.low_resource_mode))
        if update.low_resource_mode:
            settings.enable_reranker = False  # low-resource implies no reranker
            _write_env_key("ENABLE_RERANKER", "false")
        applied.append("low_resource_mode")

    if update.answer_detail is not None:
        get_runtime_prefs()["answer_detail"] = update.answer_detail
        applied.append("answer_detail")

    if update.show_confidence is not None:
        get_runtime_prefs()["show_confidence"] = update.show_confidence
        applied.append("show_confidence")

    logger.info(f"Settings updated via API: {applied}")
    return {"status": "ok", "applied": applied}
