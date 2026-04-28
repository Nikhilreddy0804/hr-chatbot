import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.core.config import settings
from backend.core.embeddings import embedding_model
from backend.models.schemas import SourceDocument
import uuid
import logging

logger = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self):
        self.client = chromadb.PersistentClient(
            path=settings.CHROMA_PERSIST_DIR,
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.CHROMA_COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def add_document(self, content: str, filename: str, doc_type: str = "policy") -> int:
        chunks = self.splitter.split_text(content)
        if not chunks:
            return 0

        ids = [str(uuid.uuid4()) for _ in chunks]
        embeddings = embedding_model.embed(chunks)
        metadatas = [{"source": filename, "doc_type": doc_type, "chunk": i} for i, _ in enumerate(chunks)]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas,
        )
        logger.info(f"Added {len(chunks)} chunks from {filename}")
        return len(chunks)

    def retrieve(self, query: str, top_k: int = None) -> list[SourceDocument]:
        k = top_k or settings.RETRIEVAL_TOP_K
        count = self.collection.count()
        if count == 0:
            return []

        query_embedding = embedding_model.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, count),
            include=["documents", "metadatas", "distances"],
        )

        sources = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            sources.append(
                SourceDocument(
                    content=doc,
                    source=meta.get("source", "unknown"),
                    score=round(1 - dist, 4),
                )
            )
        return sources

    def build_context(self, sources: list[SourceDocument]) -> str:
        if not sources:
            return ""
        parts = []
        for i, src in enumerate(sources, 1):
            parts.append(f"[Source {i} – {src.source}]\n{src.content}")
        return "\n\n---\n\n".join(parts)

    def document_count(self) -> int:
        return self.collection.count()


rag_pipeline = RAGPipeline()
