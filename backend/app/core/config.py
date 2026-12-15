from pathlib import Path

from dotenv import load_dotenv
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Locate .env from backend directory or project root
_BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
_BACKEND_ENV = _BACKEND_DIR / ".env"
_ROOT_ENV = _BACKEND_DIR.parent / ".env"

if _BACKEND_ENV.exists():
    load_dotenv(_BACKEND_ENV)
elif _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV)
else:
    load_dotenv()


class Settings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=(_BACKEND_ENV, _ROOT_ENV, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "SEC_RAG"
    ENV: str = "development"
    API_PREFIX: str = "/api"
    VERSION: str = "0.0.1"

    GEMINI_BASE_URL: str = (
        "https://generativelanguage.googleapis.com/v1beta/openai/"
    )
    GEMINI_FREE_API_KEY: str | None = None
    GEMINI_PAID_API_KEY: str | None = None
    GEMINI_THINKING_MODEL: str | None = "gemini-3.8-flash"
    GEMINI_MODEL: str = "gemini-3.1-flash-lite"

    OPENROUTER_BASE_URL: str = "https://openrouter.ai/api/v1"
    OPENROUTER_API_KEY: str | None = None
    OPENROUTER_FREE_MODEL: str | None = "openrouter/free"
    OPENROUTER_PAID_MODEL: str | None = "deepseek/deepseek-v4.1-flash"
    OPENROUTER_THINKING_MODEL: str | None = "deepseek/deepseek-v4-pro-0813"
    OPENROUTER_RERANK_MODEL: str = "voyageai/rerank-2.5-lite"
    OPENROUTER_SEARCH_MODEL: str | None = "perplexity/sonar"
    OPENROUTER_EMBEDDING_MODEL: str = "openai/text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536

    GROQ_BASE_URL: str = "https://api.groq.com/openai/v1"
    GROQ_API_KEY: str | None = None
    GROQ_MODEL: str = "openai/gpt-oss-120b"

    OCR_API_KEY: str | None = None

    # =========================
    # Qdrant Vector DB Settings
    # =========================
    QDRANT_PATH: str = "output/qdrant_db"
    QDRANT_COLLECTION: str = "sec_chunks"
    QDRANT_USE_LOCAL: bool = False
    QDRANT_URL: str | None = Field(
        default=None,
        validation_alias=AliasChoices("QDRANT_URL", "QDRANT_URI"),
    )
    QDRANT_API_KEY: str | None = None

    # =========================
    # Neo4j AuraDB Settings
    # =========================
    NEO4J_URI: str | None = None
    NEO4J_USERNAME: str | None = None
    NEO4J_PASSWORD: str | None = None
    NEO4J_QUERY_URI: str | None = None
    NEO4J_DATABASE: str | None = None

    @field_validator(
        "GEMINI_FREE_API_KEY",
        "GEMINI_PAID_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "OCR_API_KEY",
        "QDRANT_URL",
        "QDRANT_API_KEY",
        "NEO4J_URI",
        "NEO4J_USERNAME",
        "NEO4J_PASSWORD",
        "NEO4J_QUERY_URI",
        "NEO4J_DATABASE",
        mode="before",
    )
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Normalize empty/whitespace .env strings to None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def neo4j_is_configured(self) -> bool:
        """Return True when required Neo4j connection fields are present."""
        return bool(self.NEO4J_URI and self.NEO4J_USERNAME and self.NEO4J_PASSWORD)

    def get_neo4j_credentials(self) -> tuple[str, str, str, str | None]:
        """Return validated (uri, username, password, database) or raise clearly."""
        missing = [
            name
            for name, val in (
                ("NEO4J_URI", self.NEO4J_URI),
                ("NEO4J_USERNAME", self.NEO4J_USERNAME),
                ("NEO4J_PASSWORD", self.NEO4J_PASSWORD),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                f"Missing required Neo4j settings: {', '.join(missing)}."
            )
        return (
            str(self.NEO4J_URI),
            str(self.NEO4J_USERNAME),
            str(self.NEO4J_PASSWORD),
            self.NEO4J_DATABASE,
        )

    def get_qdrant_credentials(self) -> tuple[str, str]:
        """Return validated (url, api_key) for Qdrant Cloud or raise clearly."""
        missing = [
            name
            for name, val in (
                ("QDRANT_URL / QDRANT_URI", self.QDRANT_URL),
                ("QDRANT_API_KEY", self.QDRANT_API_KEY),
            )
            if not val
        ]
        if missing:
            raise ValueError(
                f"Missing required Qdrant Cloud settings: {', '.join(missing)}."
            )
        return str(self.QDRANT_URL), str(self.QDRANT_API_KEY)


settings = Settings()
