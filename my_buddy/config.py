"""Settings for my_buddy, read from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

# Inexpensive, tool-capable models offered in the picker by default.
# Prices and availability change: run `my_buddy models` to check the live list.
DEFAULT_MODELS = [
    "openai/gpt-4o-mini",
    "google/gemini-2.5-flash",
    "qwen/qwen3-coder",
    "deepseek/deepseek-chat-v3.1",
]

# Folder (next to the harness, never inside the workspace) for run logs and caches.
DATA_DIR_NAME = ".my_buddy"


@dataclass
class Settings:
    api_key: str | None
    default_model: str | None
    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    base_url: str = OPENROUTER_BASE_URL
    request_timeout_s: float = 120.0
    max_retries: int = 3

    @classmethod
    def load(cls) -> "Settings":
        # Look for .env in the current folder and in the harness repo root.
        load_dotenv()
        load_dotenv(Path(__file__).resolve().parent.parent / ".env")
        models_env = os.getenv("MY_BUDDY_MODELS", "").strip()
        models = [m.strip() for m in models_env.split(",") if m.strip()] or list(DEFAULT_MODELS)
        return cls(
            api_key=os.getenv("OPENROUTER_API_KEY") or None,
            default_model=os.getenv("MY_BUDDY_MODEL") or None,
            models=models,
            base_url=os.getenv("MY_BUDDY_BASE_URL") or OPENROUTER_BASE_URL,
        )


def data_dir() -> Path:
    """Return the harness data folder (created on demand)."""
    path = Path(__file__).resolve().parent.parent / DATA_DIR_NAME
    path.mkdir(exist_ok=True)
    return path
