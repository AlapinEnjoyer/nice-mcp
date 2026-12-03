"""Application and build configuration."""

import logging
import sys
from enum import StrEnum
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_DENSE_MODEL_ID = "Alibaba-NLP/gte-modernbert-base"


class RetrieverMode(StrEnum):
    """Retrieval strategies selectable at runtime."""

    BM25 = "bm25"
    DENSE = "dense"
    HYBRID = "hybrid"


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables."""

    model_config = SettingsConfigDict(env_prefix="NICE_MCP_", frozen=True)

    snapshot_path: Path = Path("data/current")
    dense_device: str = "auto"
    retriever: RetrieverMode = RetrieverMode.HYBRID
    verify_on_startup: bool = True
    log_level: str = "INFO"
    host: str = "127.0.0.1"
    port: int = 8000


def configure_logging(level: str = "INFO") -> None:
    """Configure stderr logging so stdio MCP stdout traffic stays clean."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
    if numeric_level > logging.DEBUG:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide validated runtime settings."""
    return Settings()


class BuildConfig(BaseModel):
    """Deterministic corpus-build configuration."""

    model_config = ConfigDict(frozen=True)

    source_index_url: str = "https://nicegui.io/static/search_index.json"
    preferred_tokens: int = 450
    hard_tokens: int = 500
    tokenizer: str = DEFAULT_DENSE_MODEL_ID
