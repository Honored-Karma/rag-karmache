from __future__ import annotations

import hashlib
from typing import Sequence

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL
from pdf_loader import TextChunk


class VectorStore:
    def __init__(self, persist_dir=CHROMA_DIR, model_name: str = EMBEDDING_MODEL):
        self.persist_dir = persist_dir
        self.model_name = model_name
        self._model: SentenceTransformer | None = None
        self._client = chromadb.PersistentClient(
            path=str(persist_dir),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def _chunk_id(self, chunk: TextChunk) -> str:
        raw = f"{chunk.source}:{chunk.page}:{chunk.chunk_index}:{chunk.text[:80]}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def _encode(self, texts: Sequence[str], *, query: bool = False) -> list[list[float]]:
        if "bge" in self.model_name.lower():
            prefix = "query: " if query else "passage: "
            texts = [prefix + t for t in texts]
        elif "e5" in self.model_name.lower():
            prefix = "query: " if query else "passage: "
            texts = [prefix + t for t in texts]
        embeddings = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def add_chunks(self, chunks: list[TextChunk], batch_size: int = 64) -> int:
        if not chunks:
            return 0

        added = 0
        for i in tqdm(range(0, len(chunks), batch_size), desc="Индексация"):
            batch = chunks[i : i + batch_size]
            ids = [self._chunk_id(c) for c in batch]
            documents = [c.text for c in batch]
            metadatas = [
                {"source": c.source, "page": c.page, "chunk_index": c.chunk_index}
                for c in batch
            ]
            embeddings = self._encode(documents, query=False)
            self._collection.upsert(
                ids=ids,
                documents=documents,
                metadatas=metadatas,
                embeddings=embeddings,
            )
            added += len(batch)
        return added

    def search(self, query: str, top_k: int = 6) -> list[dict]:
        if self._collection.count() == 0:
            return []

        query_embedding = self._encode([query], query=True)[0]
        result = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict] = []
        for doc, meta, dist in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        ):
            hits.append(
                {
                    "text": doc,
                    "source": meta["source"],
                    "page": meta["page"],
                    "score": 1 - dist,
                }
            )
        return hits

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
