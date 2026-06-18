from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenRouter
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_site_url: str = ""
    openrouter_app_name: str = "alpha-centurion"

    # InsForge / Postgres
    database_url: str = ""
    insforge_url: str = ""
    insforge_anon_key: str = ""
    insforge_auth_required: bool = False
    s3_endpoint_url: str = ""
    s3_bucket: str = "documents"
    s3_access_key: str = ""
    s3_secret_key: str = ""
    s3_region: str = "us-east-2"

    # Vector store
    vector_store: str = "memory"  # memory | pgvector | qdrant
    memory_store_path: str = ""  # if set, the memory store persists to this JSON file
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "centurion"

    # Embeddings
    embedding_provider: str = "hash"  # api | local | hash
    embedding_model: str = "BAAI/bge-m3"
    embedding_api_base: str = ""
    embedding_api_key: str = ""
    embedding_dim: int = 1024

    # Obsidian
    obsidian_vault_path: str = ""
    obsidian_exclude_tags: str = "draft,outdated"
    obsidian_exclude_folders: str = "templates,archive"

    # App
    timezone: str = "America/Toronto"
    upload_dir: str = "data/uploads"
    search_api_key: str = ""

    # Web crawling (Firecrawl — https://firecrawl.dev)
    firecrawl_api_key: str = ""
    firecrawl_crawl_limit: int = 10

    # GBrain hybrid memory (https://github.com/garrytan/gbrain)
    gbrain_mcp_url: str = ""  # e.g. http://localhost:3131/mcp
    gbrain_token: str = ""  # from: gbrain auth create "centurion"
    gbrain_top_k: int = 6

    @property
    def exclude_tags(self) -> set[str]:
        return {t.strip().lower() for t in self.obsidian_exclude_tags.split(",") if t.strip()}

    @property
    def exclude_folders(self) -> set[str]:
        return {f.strip().lower() for f in self.obsidian_exclude_folders.split(",") if f.strip()}

    @property
    def vault_path(self) -> Path | None:
        return Path(self.obsidian_vault_path).expanduser() if self.obsidian_vault_path else None

    @property
    def s3_configured(self) -> bool:
        return bool(self.s3_endpoint_url and self.s3_access_key and self.s3_secret_key and self.s3_bucket)


@lru_cache
def get_settings() -> Settings:
    return Settings()
