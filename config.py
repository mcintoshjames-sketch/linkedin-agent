"""Configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Config:
    xai_api_key: str = field(default_factory=lambda: os.environ.get("XAI_API_KEY", ""))
    xai_model: str = field(default_factory=lambda: os.environ.get("XAI_MODEL", "grok-4-1-fast"))
    xai_base_url: str = "https://api.x.ai/v1"
    li_at_cookie: str = field(default_factory=lambda: os.environ.get("LI_AT_COOKIE", ""))

    def validate(self) -> None:
        if not self.xai_api_key:
            raise ValueError("XAI_API_KEY is required. Set it in .env")


def load_config() -> Config:
    cfg = Config()
    cfg.validate()
    return cfg
