import os
import ssl
import logging
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from backend.core.config import settings

# Bypass corporate SSL for all outbound connections
ssl._create_default_https_context = ssl._create_unverified_context
os.environ["CURL_CA_BUNDLE"] = ""
os.environ["REQUESTS_CA_BUNDLE"] = ""
os.environ["PYTHONHTTPSVERIFY"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384


class EmbeddingModel:
    """Offline embedding using sklearn HashingVectorizer — no downloads needed."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._vectorizer = HashingVectorizer(
                n_features=EMBEDDING_DIM,
                norm="l2",
                alternate_sign=False,
                analyzer="word",
                ngram_range=(1, 2),
            )
        return cls._instance

    def embed(self, texts: list[str]) -> list[list[float]]:
        matrix = self._vectorizer.transform(texts).toarray().astype(np.float32)
        return matrix.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed([text])[0]


embedding_model = EmbeddingModel()
