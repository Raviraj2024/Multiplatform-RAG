from functools import lru_cache
from os import getenv

from dotenv import dotenv_values
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Web URL QA"
    gemini_api_key: str | None = Field(default=None)
    gemini_model: str = "gemini-2.5-flash"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 900
    chunk_overlap: int = 150
    dense_top_k: int = 24
    bm25_top_k: int = 30
    rerank_top_k: int = 5
    request_timeout_seconds: int = 45

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    def resolved_gemini_api_key(self) -> str | None:
        env_file = dotenv_values(".env")
        return (
            self.gemini_api_key
            or getenv("GOOGLE_API_KEY")
            or getenv("GEMINI_API_KEY")
            or getenv("GEMINI-API-KEY")
            or env_file.get("GOOGLE_API_KEY")
            or env_file.get("GEMINI_API_KEY")
            or env_file.get("GEMINI-API-KEY")
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
