import re
from io import StringIO
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from pydantic import Field, PrivateAttr, field_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
ENV_ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*=")


class Settings(BaseSettings):
    model_path: Path = Path("models/current.pt")
    main_model: Path = Path("models/main_best.pt")
    defect_model: Path = Path("models/defect_best.pt")
    conf_threshold: float = Field(0.4, ge=0, le=1)
    uncertain_below: float = Field(0.6, ge=0, le=1)
    imgsz: int = Field(640, gt=0)
    max_upload_mb: float = Field(10, gt=0)
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:1.5b"
    ollama_timeout: float = Field(60, gt=0)
    ollama_keep_alive: str = "30m"
    summary_language: str = "English"
    cors_origins: str | None = None
    allowed_origins: str | None = None
    _summary_prompt: str = PrivateAttr(default="")

    @field_validator("model_path", "main_model", "defect_model")
    @classmethod
    def resolve_model_path(cls, path: Path) -> Path:
        return (PROJECT_ROOT / path).resolve()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple:
        return init_settings, env_settings, cls.backend_dotenv

    @classmethod
    def backend_dotenv(cls) -> dict[str, Any]:
        if not ENV_PATH.is_file():
            return {}
        # Parse only backend settings and disable interpolation of unrelated secrets.
        with ENV_PATH.open(encoding="utf-8-sig") as env_file:
            lines = [
                line for line in env_file
                if (match := ENV_ASSIGNMENT.match(line))
                and match[1].lower() in cls.model_fields
            ]
        return {
            key.lower(): value for key, value in
            dotenv_values(stream=StringIO("".join(lines)), interpolate=False).items()
            if value is not None
        }

    @property
    def cors_origin_list(self) -> list[str]:
        defaults = "http://localhost:5173,http://127.0.0.1:5173"
        origins = self.cors_origins if self.cors_origins is not None else self.allowed_origins
        return [origin.strip() for origin in (defaults if origins is None else origins).split(",") if origin.strip()]

    @property
    def max_upload_bytes(self) -> int:
        return int(self.max_upload_mb * 1024 * 1024)
