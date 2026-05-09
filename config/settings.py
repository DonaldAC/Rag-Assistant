from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ #
    # API keys                                                             #
    # ------------------------------------------------------------------ #
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # ------------------------------------------------------------------ #
    # Paths                                                                #
    # ------------------------------------------------------------------ #
    base_dir: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = base_dir / "data"
    faiss_index_dir: Path = data_dir / "faiss_index"
    metadata_dir: Path = data_dir / "metadata"

    # ------------------------------------------------------------------ #
    # Embedding model                                                      #
    # ------------------------------------------------------------------ #
    embedding_model: str = "all-MiniLM-L6-v2"

    # ------------------------------------------------------------------ #
    # LLM                                                                  #
    # ------------------------------------------------------------------ #
    llm_model: str = "claude-haiku-4-5-20251001"
    llm_temperature: float = 0.0
    llm_max_tokens: int = 1024

    # ------------------------------------------------------------------ #
    # Chunking                                                             #
    # ------------------------------------------------------------------ #
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # ------------------------------------------------------------------ #
    # Retrieval                                                            #
    # ------------------------------------------------------------------ #
    top_k: int = 3
    score_threshold: float = 0.5

    # ------------------------------------------------------------------ #
    # Memory                                                               #
    # ------------------------------------------------------------------ #
    memory_type: str = "buffer"          # "buffer" | "summary"
    max_token_limit: int = 2000         

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Auto-create data directories on first load
        self.faiss_index_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)

