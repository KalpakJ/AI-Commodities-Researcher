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
    gie_api_key: SecretStr | None = Field(default=None, description="GIE AGSI+/ALSI API key.")
    entsoe_api_key: SecretStr | None = Field(default=None, description="ENTSO-E API token.")
    anthropic_api_key: SecretStr | None = Field(default=None, description="Claude API key.")
