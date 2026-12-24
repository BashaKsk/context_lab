"""Settings from environment variables and the project's .env file."""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_prefix="CONTEXTLAB_",
        extra="ignore",
        frozen=True,
        env_ignore_empty=True,
        populate_by_name=True,
    )

    main_model: str = "deepseek:deepseek-flash"
    utility_model: str = "deepseek:deepseek-flash"
    thinking: Literal["none", "low", "high", "max"] = "low"

    deepseek_api_key: SecretStr | None = Field(default=None, validation_alias="DEEPSEEK_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, validation_alias="OPENAI_API_KEY")
    tavily_api_key: SecretStr | None = Field(default=None, validation_alias="TAVILY_API_KEY")
    composio_api_key: SecretStr | None = Field(default=None, validation_alias="COMPOSIO_API_KEY")
    gmail_login_id: str | None = Field(default=None, validation_alias="COMPOSIO_GMAIL_LOGIN_ID")
    langsmith_api_key: SecretStr | None = Field(default=None, validation_alias="LANGSMITH_API_KEY")
    langsmith_tracing: bool = Field(default=False, validation_alias="LANGSMITH_TRACING")

    max_output_tokens: int = Field(default=16_000, ge=256)
    request_timeout_s: float = Field(default=120, gt=0)
    model_folder: Path = Path("~/.cache/contextlab")
    max_upload_mb: int = Field(default=50, ge=1)
    max_chunks: int = Field(default=5_000, ge=100)
    max_events: int = Field(default=5_000, ge=100)
    max_snapshots: int = Field(default=600, ge=10)
    poll_interval_s: float = Field(default=0.4, ge=0.1, le=5)
    redact_pii: bool = True
    run_seconds: int = Field(default=360, ge=10)
    run_tokens: int = Field(default=300_000, ge=5_000)

    def secret_values(self) -> list[str]:
        """Real secret values, used only to redact them."""
        fields = (getattr(self, name) for name in type(self).model_fields)
        return [field.get_secret_value() for field in fields if isinstance(field, SecretStr)]


def configure_tracing(settings: Settings) -> None:
    """Make tracing follow our setting even if the shell has it switched on.

    Tracing sends prompts and documents to LangSmith, so it must be a choice.
    """
    enabled = settings.langsmith_tracing and settings.langsmith_api_key is not None
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ.pop(name, None)
    os.environ["LANGSMITH_TRACING"] = "true" if enabled else "false"
    if enabled:
        os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
