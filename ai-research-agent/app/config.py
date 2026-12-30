
"""Central configuration. All secrets come from environment variables / .env."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class ConfigError(RuntimeError):
    """Raised when required configuration is missing or invalid."""


def _bounded_int(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read an integer environment variable and enforce its allowed range."""
    raw = os.getenv(name, str(default))

    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a valid integer.") from exc

    if not minimum <= value <= maximum:
        raise ConfigError(
            f"{name} must be between {minimum} and {maximum}."
        )

    return value


class Settings:
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    openai_base_url: str | None = os.getenv("OPENAI_BASE_URL") or None
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY", "")
    embedding_base_url: str | None = (
        os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL") or None
    )

    tavily_api_key: str = os.getenv("TAVILY_API_KEY", "")

    max_subquestions: int = int(os.getenv("MAX_SUBQUESTIONS", "4"))
    results_per_query: int = int(os.getenv("RESULTS_PER_QUERY", "4"))
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "6"))
    max_revisions: int = _bounded_int("MAX_REVISIONS", 1, 0, 3)
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "10"))
    max_upload_files: int = 5

    # --- security / abuse protection ---
    api_keys_raw: str = os.getenv("API_KEYS", "")
    api_key: str = os.getenv("API_KEY", "")
    rate_research_per_hour: int = int(os.getenv("RATE_RESEARCH_PER_HOUR", "20"))
    rate_research_per_day: int = int(os.getenv("RATE_RESEARCH_PER_DAY", "100"))
    rate_chat_per_minute: int = int(os.getenv("RATE_CHAT_PER_MINUTE", "30"))
    max_concurrent_jobs: int = int(os.getenv("MAX_CONCURRENT_JOBS", "2"))
    max_stored_jobs: int = int(os.getenv("MAX_STORED_JOBS", "200"))
    scraper_max_bytes: int = int(os.getenv("SCRAPER_MAX_BYTES", "2000000"))

    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    api_url: str = os.getenv("API_URL", "http://127.0.0.1:8000")

    @property
    def chroma_dir(self) -> str:
        return str(self.data_dir / "chroma")

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    def require_llm_key(self) -> None:
        if not self.openai_api_key:
            raise ConfigError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )


settings = Settings()
settings.reports_dir.mkdir(parents=True, exist_ok=True)
