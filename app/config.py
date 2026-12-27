from functools import lru_cache
import logging
from typing import List, Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings loaded from environment variables, .env, or AWS SSM Parameter Store."""

    app_name: str = "help-me-in-ITR"
    app_version: str = "1.0.0"
    assessment_year: str = "AY 2026-27"
    financial_year: str = "FY 2025-26"

    # CORS (comma-separated origins, or "*" for public demo)
    cors_origins: str = "*"

    # LLM Provider settings
    llm_provider: Literal["groq", "ollama", "fallback"] = "fallback"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_api_url: str = "https://api.groq.com/openai/v1/chat/completions"

    # AWS SSM Parameter Store (Standard Tier, $0/month) for serverless deployments
    aws_region: str = "ap-south-1"
    ssm_groq_api_key_param: str = ""

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # Vector DB & Hybrid Retrieval settings
    qdrant_url: str = ":memory:"
    qdrant_collection: str = "indian_itr_rules"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    kb_data_dir: str = "data/tax_rules"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def get_cors_origins(self) -> List[str]:
        raw = self.cors_origins.strip()
        if not raw or raw == "*":
            return ["*"]
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    def resolve_groq_api_key(self) -> str:
        """Return GROQ_API_KEY from env/.env, or lazily fetch from AWS SSM Parameter Store."""
        if self.groq_api_key and self.groq_api_key.strip():
            return self.groq_api_key.strip()
        if not self.ssm_groq_api_key_param:
            return ""
        return (_fetch_ssm_parameter(self.ssm_groq_api_key_param, self.aws_region) or "").strip()


@lru_cache(maxsize=8)
def _fetch_ssm_parameter(param_name: str, region: str) -> Optional[str]:
    """Fetch a SecureString parameter from AWS SSM Parameter Store (cached per Lambda warm container)."""
    try:
        import boto3

        ssm = boto3.client("ssm", region_name=region)
        response = ssm.get_parameter(Name=param_name, WithDecryption=True)
        return response.get("Parameter", {}).get("Value", "")
    except Exception as exc:
        logger.warning("Could not fetch SSM parameter '%s': %s", param_name, exc)
        return None


@lru_cache
def get_settings() -> Settings:
    return Settings()
