from __future__ import annotations

from functools import lru_cache
from typing import Iterable
import chromadb

from app.core.config import get_settings
from app.services.chunker import Chunk


class VectorStore:
    def __init__(self) -> None:
        settings = get_settings()
        self.client = chromadb.PersistentClient(path=settings.chroma_path)
        self.collection_name = settings.chroma_collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_provider": settings.embedding_provider,
                "embedding_model": settings.embedding_model,
            },
        )
        metadata = self.collection.metadata or {}
        stored_model = metadata.get("embedding_model")
        if stored_model and stored_model != settings.embedding_model:
            raise RuntimeError(
                f"Chroma collection '{self.collection_name}' is configured for "
                f"{stored_model}, not {settings.embedding_model}. Select a separate "
                "CHROMA_COLLECTION for each embedding model."
            )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk], embeddings, batch_size: int = 128) -> None:
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start:start + batch_size]
            vectors = embeddings[start:start + batch_size]
            self.collection.upsert(
                ids=[c.id for c in batch],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
                embeddings=vectors.tolist(),
            )

    def existing_chunk_ids(self, batch_size: int = 1000) -> set[str]:
        """Return IDs already indexed so interrupted ingestion can resume safely."""
        ids: set[str] = set()
        offset = 0
        while True:
            result = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=[],
            )
            batch_ids = result.get("ids", [])
            ids.update(batch_ids)
            if len(batch_ids) < batch_size:
                break
            offset += batch_size
        return ids

    def delete_records(self, record_ids: list[str], batch_size: int = 100) -> None:
        """Delete every indexed chunk belonging to the given source records."""
        for start in range(0, len(record_ids), batch_size):
            batch = record_ids[start:start + batch_size]
            if batch:
                self.collection.delete(where={"record_id": {"$in": batch}})

    def delete_by_law_names(self, law_names: list[str], batch_size: int = 100) -> None:
        """Delete chunks for explicitly excluded dataset records."""
        for start in range(0, len(law_names), batch_size):
            batch = law_names[start:start + batch_size]
            if batch:
                self.collection.delete(where={"law_name": {"$in": batch}})

    def query(self, query_embedding, top_k: int):
        if self.collection.count() == 0:
            return []
        result = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        items = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for cid, doc, meta, distance in zip(ids, docs, metas, distances):
            items.append({
                "id": cid,
                "text": doc,
                "metadata": meta or {},
                "distance": float(distance),
            })
        return items

    def get_all_chunks(self, batch_size: int = 1000):
        """Read the already chunked collection in stable ID order, with pagination."""
        items = []
        offset = 0
        while True:
            result = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = result.get("ids", [])
            items.extend(
                {"id": cid, "text": doc or "", "metadata": meta or {}}
                for cid, doc, meta in zip(
                    ids,
                    result.get("documents", []),
                    result.get("metadatas", []),
                )
            )
            if len(ids) < batch_size:
                break
            offset += len(ids)
        return items


@lru_cache
def get_vector_store() -> VectorStore:
    return VectorStore()
