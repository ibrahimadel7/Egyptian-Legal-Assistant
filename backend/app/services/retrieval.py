from __future__ import annotations

import logging
from collections.abc import Callable

from app.core.config import get_settings
from app.services.embeddings import get_embedding_service
from app.services.vector_store import get_vector_store
from app.services.bm25_store import get_bm25_store

logger = logging.getLogger(__name__)


class RetrievalService:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.store = get_vector_store()
        self.embedder = None
        self.bm25 = get_bm25_store()
        self.strategy_used = "vector"

    def search(self, query: str) -> list[dict]:
        if self.store.collection.count() == 0:
            return []
        if self.settings.retrieval_strategy.lower() == "vector":
            self.strategy_used = "vector"
            return self.search_vector(query)
        if not self.bm25.available:
            logger.warning("BM25 index unavailable; falling back to vector retrieval.")
            self.strategy_used = "vector"
            return self.search_vector(query)
        try:
            if self.embedder is None:
                self.embedder = get_embedding_service()
            vector = self.embedder.embed_query(query)
        except Exception as exc:
            if not self.bm25.available:
                raise
            logger.warning(
                "Query embedding failed (%s); using BM25-only retrieval.",
                type(exc).__name__,
            )
            bm25_items = self._confirm_current_chunks(
                self.bm25.search(query, self.settings.bm25_retrieval_k)
            )
            self.strategy_used = "bm25"
            return bm25_items[: self.settings.top_k]
        vector_items = self.store.query(vector, self.settings.vector_retrieval_k)
        bm25_items = self._confirm_current_chunks(
            self.bm25.search(query, self.settings.bm25_retrieval_k)
        )
        by_id = {}
        vector_weight = self.settings.vector_retrieval_weight
        bm25_weight = self.settings.bm25_retrieval_weight
        for method, items, weight in (
            ("vector", vector_items, vector_weight),
            ("bm25", bm25_items, bm25_weight),
        ):
            for position, item in enumerate(items, 1):
                rank = item.get("retrieval", {}).get(f"{method}_rank") or position
                existing = by_id.get(item["id"])
                if existing is None:
                    existing = {**item, "retrieval": {
                        "vector_rank": None, "bm25_rank": None,
                        "retrieved_by": [], "rrf_score": 0.0,
                    }}
                    by_id[item["id"]] = existing
                if method == "vector":
                    existing["distance"] = item["distance"]
                existing["retrieval"][f"{method}_rank"] = rank
                existing["retrieval"]["retrieved_by"].append(method)
                existing["retrieval"]["rrf_score"] += weight / (self.settings.rrf_constant + rank)
        fused = sorted(
            by_id.values(),
            key=lambda item: (-item["retrieval"]["rrf_score"], item["id"]),
        )
        self.strategy_used = "hybrid"
        return fused[: self.settings.top_k]

    def _confirm_current_chunks(self, items: list[dict]) -> list[dict]:
        """Drop BM25 results that are no longer present in canonical Chroma storage."""
        if not items:
            return []
        indexed = self.store.collection.get(
            ids=list(dict.fromkeys(item["id"] for item in items)),
            include=["documents", "metadatas"],
        )
        current = {
            chunk_id: (document or "", metadata or {})
            for chunk_id, document, metadata in zip(
                indexed.get("ids", []),
                indexed.get("documents", []),
                indexed.get("metadatas", []),
            )
        }
        return [
            item for item in items
            if current.get(item["id"]) == (item["text"], item["metadata"])
        ]

    def search_vector(self, query: str) -> list[dict]:
        if self.embedder is None:
            self.embedder = get_embedding_service()
        vector = self.embedder.embed_query(query)
        items = self.store.query(vector, self.settings.top_k)
        for rank, item in enumerate(items, 1):
            item["retrieval"] = {
                "vector_rank": rank,
                "bm25_rank": None,
                "retrieved_by": ["vector"],
                "rrf_score": 0.0,
            }
        return items

    def classify_evidence(self, chunks: list[dict]) -> dict:
        origins = {
            method
            for item in chunks
            for method in item.get("retrieval", {}).get("retrieved_by", [])
        }
        return {
            "strategy": self.strategy_used,
            "methods_used": [method for method in ("vector", "bm25") if method in origins],
            "vector_chunks": sum("vector" in item.get("retrieval", {}).get("retrieved_by", []) for item in chunks),
            "bm25_chunks": sum("bm25" in item.get("retrieval", {}).get("retrieved_by", []) for item in chunks),
            "overlapping_chunks": sum(len(item.get("retrieval", {}).get("retrieved_by", [])) > 1 for item in chunks),
        }

    def build_context(self, chunks: list[dict], fits: Callable[[str], bool]) -> tuple[str, list[dict]]:
        seen = set()
        blocks = []
        sources = []
        for item in chunks:
            meta = item["metadata"]
            label = f"S{len(sources) + 1}"
            header = (
                f"[{label}] السجل: {meta.get('law_name', 'غير محدد')} | "
                f"التصنيف: {meta.get('category_path', '')} | "
                f"الوحدة: {meta.get('unit_label', '')} | "
                f"نوع الوحدة: {meta.get('unit_type', '')}"
            )
            body = item["text"]
            block = f"{header}\nالنص:\n{body}"
            if body.strip() in seen or not fits("\n\n".join([*blocks, block])):
                continue
            seen.add(body.strip())
            blocks.append(block)
            sources.append({
                "source_id": label,
                "chunk_id": item["id"],
                "law_name": meta.get("law_name", "غير محدد"),
                "categories": meta.get("category_path", ""),
                "unit_label": meta.get("unit_label", ""),
                "unit_type": meta.get("unit_type", ""),
                "article_number": meta.get("article_number", ""),
                "excerpt": body,
                    "distance": item.get("distance"),
                    "retrieval": item.get("retrieval", {}),
            })
        return "\n\n".join(blocks), sources
