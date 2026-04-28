from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # App
    APP_NAME: str = "HR Chatbot"
    DEBUG: bool = False

    # LLM
    MODEL_NAME: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    FINETUNED_MODEL_PATH: str = "./training/output/hr-llama"
    USE_FINETUNED: bool = False
    MAX_NEW_TOKENS: int = 512
    TEMPERATURE: float = 0.7
    TOP_P: float = 0.9
    HF_TOKEN: str = ""

    # ChromaDB
    CHROMA_PERSIST_DIR: str = "./chroma_db"
    CHROMA_COLLECTION: str = "hr_documents"
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # RAG
    RETRIEVAL_TOP_K: int = 4
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 64

    # CORS
    ALLOWED_ORIGINS: list[str] = ["http://localhost:8501", "http://127.0.0.1:8501"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
