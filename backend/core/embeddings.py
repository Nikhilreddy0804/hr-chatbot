from sentence_transformers import SentenceTransformer
from backend.core.config import settings
import numpy as np


class EmbeddingModel:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._model = None
        return cls._instance

    def load(self):
        if self._model is None:
            self._model = SentenceTransformer(settings.EMBEDDING_MODEL)

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.load()
        embeddings = self._model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


embedding_model = EmbeddingModel()
