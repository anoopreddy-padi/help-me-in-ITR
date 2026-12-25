from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    app_name: str = "help-me-in-ITR"
    app_version: str = "1.0.0"
    assessment_year: str = "AY 2026-27"
    financial_year: str = "FY 2025-26"

    # LLM Provider settings
    llm_provider: Literal["groq", "ollama", "fallback"] = "fallback"
    groq_api_key: str = ""
    groq_model: str = "llama-3.3-70b-versatile"
    groq_api_url: str = "https://api.groq.com/openai/v1/chat/completions"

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


@lru_cache
def get_settings() -> Settings:
    return Settings()
