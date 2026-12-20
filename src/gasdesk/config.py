"""Runtime settings, read from environment variables or a local .env file."""

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """GasDesk settings. Every field can be set with a GASDESK_-prefixed env var."""

    model_config = SettingsConfigDict(
        env_prefix="GASDESK_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    database_url: str = Field(
        default="postgresql://gasdesk:gasdesk@localhost:5432/gasdesk",
        description="Postgres (with pgvector) connection string.",
    )
    arctic_uri: str = Field(
        default="lmdb://data/arcticdb?map_size=2GB",
        description="ArcticDB URI for time series. LMDB is a local folder, no server needed.",
    )
    gie_api_key: SecretStr | None = Field(default=None, description="GIE AGSI+/ALSI API key.")
    eia_api_key: SecretStr | None = Field(default=None, description="US EIA open data API key.")
    fred_api_key: SecretStr | None = Field(default=None, description="St. Louis Fed FRED API key.")
    entsoe_api_key: SecretStr | None = Field(default=None, description="ENTSO-E API token.")
    gemini_api_key: SecretStr | None = Field(
        default=None, description="Google Gemini API key (from Google AI Studio)."
    )
    gemini_model: str = Field(
        default="gemini-3.8-flash",
        description="Gemini model for the agent. Any model on your AI Studio tier works.",
    )
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Local fastembed model for report search (384 dims), or 'hash' for an "
        "offline keyword-only stand-in.",
    )
    embedding_cache: str = Field(
        default="data/models",
        description="Folder the embedding model is downloaded to (once, about 70 MB).",
    )
    report_min_similarity: float | None = Field(
        default=None,
        description="Cosine similarity below which a report passage is unrelated to the query "
        "(unless it matches the query's words). Default: 0.70, set for bge-small.",
    )
