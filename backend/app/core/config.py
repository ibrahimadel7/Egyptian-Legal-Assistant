from functools import lru_cache
from pathlib import Path
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Resolve relative storage paths from the backend package, independent of cwd.
BACKEND_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "Egyptian Legal Assistant API"
    api_prefix: str = "/api/v1"
    llm_provider: str = "ollama"
    ollama_base_url: str = "http://localhost:11435/v1"
    ollama_model: str = "gemma4:e4b-ctx8192"
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"

    embedding_provider: str = "sovereigneg"
    embedding_model: str = "qwen3-embedding-8b"
    embedding_device: str = "cuda"
    embedding_batch_size: int = 32
    sovereigneg_api_key: str = ""
    sovereigneg_base_url: str = "https://backend.sovereigneg.com/v1"
    embedding_query_instruction: str = (
        "Given a question about Egyptian law, retrieve relevant legal passages that answer it."
    )

    dataset_path: str = "data/source.parquet"
    chroma_path: str = str(BACKEND_DIR / "chroma_db")
    chroma_collection: str = "egyptian_legal_chunks_qwen3_8b"
    bm25_index_path: str = str(BACKEND_DIR / "bm25_index.pkl")
    sqlite_path: str = "./storage/conversations.sqlite3"

    top_k: int = 5
    retrieval_strategy: str = "hybrid"
    vector_retrieval_k: int = 10
    bm25_retrieval_k: int = 10
    vector_retrieval_weight: float = 0.5
    bm25_retrieval_weight: float = 0.5
    rrf_constant: int = 60
    max_cosine_distance: float = 0.65
    chunk_max_tokens: int = 220
    model_context_window: int = 8192
    max_context_tokens: int = 6000

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    @field_validator("chroma_path", "bm25_index_path", mode="before")
    @classmethod
    def resolve_backend_paths(cls, value: str | Path) -> str:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = BACKEND_DIR / path
        return str(path.resolve())

    @property
    def cors_origin_list(self) -> list[str]:
        return [x.strip() for x in self.cors_origins.split(",") if x.strip()]

    def ensure_directories(self) -> None:
        Path(self.chroma_path).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_path).parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
