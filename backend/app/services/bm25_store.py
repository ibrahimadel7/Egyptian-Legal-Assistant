from __future__ import annotations

import hashlib
import heapq
import logging
import os
import pickle
import shutil
import re
import tempfile
from pathlib import Path
from threading import Lock

from app.core.config import get_settings
from app.services.arabic_text import normalize_arabic_for_retrieval
from functools import lru_cache
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)
_TOKEN_SPLIT = re.compile(r"[^\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    text = normalize_arabic_for_retrieval(text)
    return [token for token in _TOKEN_SPLIT.split(text.lower()) if token]


class BM25Store:
    """Persistent BM25 index over Chroma's canonical chunks."""

    VERSION = 1

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or get_settings().bm25_index_path)
        self.sync_marker = self.path.with_suffix(self.path.suffix + ".syncing")
        self.documents: list[dict] = []
        self.index = None
        self.fingerprint = ""
        self.load_error: str | None = "index_missing"
        if self.path.exists():
            self.load()

    def load(self) -> bool:
        try:
            if self.sync_marker.exists():
                self.load_error = "ingestion_in_progress"
                logger.warning("BM25 index marked out of sync; hybrid retrieval is disabled.")
                return False
            with self.path.open("rb") as handle:
                payload = pickle.load(handle)
            if payload.get("version") != self.VERSION:
                self.load_error = "incompatible_index"
                logger.warning("BM25 index version is incompatible: %s", self.path)
                return False
            self.documents = payload["documents"]
            self.index = payload["index"]
            self.fingerprint = payload["fingerprint"]
            self.load_error = None
            return True
        except ModuleNotFoundError as exc:
            self.load_error = f"missing_module:{exc.name}"
            logger.exception("Missing dependency while loading BM25 index at %s", self.path)
            return False
        except Exception as exc:
            self.load_error = type(exc).__name__
            logger.exception("Could not load BM25 index at %s", self.path)
            return False

    @property
    def available(self) -> bool:
        return self.index is not None and not self.sync_marker.exists()

    def rebuild_from_chroma(self, preserve_previous: bool = True) -> int:
        from rank_bm25 import BM25Okapi

        documents = get_vector_store().get_all_chunks()
        documents = [item for item in documents if item["text"].strip()]
        documents.sort(key=lambda item: item["id"])
        corpus = [tokenize(item["text"]) for item in documents]
        if not documents:
            raise RuntimeError("Cannot build BM25 index because Chroma contains no chunks.")
        digest = hashlib.sha256()
        for item in documents:
            digest.update(item["id"].encode("utf-8"))
            digest.update(b"\0")
            digest.update(item["text"].encode("utf-8"))
            digest.update(b"\0")
        index = BM25Okapi(corpus)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=self.path.name, suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "wb") as handle:
                pickle.dump({
                    "version": self.VERSION,
                    "fingerprint": digest.hexdigest(),
                    "documents": documents,
                    "index": index,
                }, handle, protocol=pickle.HIGHEST_PROTOCOL)
            previous_path = self.path.with_suffix(self.path.suffix + ".previous")
            if preserve_previous and self.path.exists():
                shutil.copy2(self.path, previous_path)
            elif not preserve_previous:
                previous_path.unlink(missing_ok=True)
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        self.documents, self.index, self.fingerprint = documents, index, digest.hexdigest()
        self.load_error = None
        self.sync_marker.unlink(missing_ok=True)
        logger.info("Built BM25 index with %s chunks (%s)", len(documents), self.fingerprint[:12])
        return len(documents)

    def search(self, query: str, top_k: int) -> list[dict]:
        if not self.available:
            return []
        scores = self.index.get_scores(tokenize(query))
        ranked = heapq.nsmallest(
            top_k,
            range(len(scores)),
            key=lambda i: (-float(scores[i]), self.documents[i]["id"]),
        )
        result = []
        for index, position in enumerate(ranked, 1):
            score = float(scores[position])
            if score <= 0:
                continue
            item = self.documents[position]
            result.append({
                **item,
                "distance": None,
                "retrieval": {
                    "vector_rank": None,
                    "bm25_rank": index,
                    "retrieved_by": ["bm25"],
                    "rrf_score": 0.0,
                    "bm25_score": score,
                },
            })
        return result


_cache_lock = Lock()


@lru_cache(maxsize=1)
def _store_for_file(path: Path, revision: tuple[int, int, int] | None, syncing: bool) -> BM25Store:
    # Each published file gets its own snapshot for in-flight searches.
    return BM25Store(path)


def get_bm25_store() -> BM25Store:
    path = Path(get_settings().bm25_index_path).resolve()
    with _cache_lock:
        try:
            stat = path.stat()
            revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            revision = None
        syncing = path.with_suffix(path.suffix + ".syncing").exists()
        return _store_for_file(path, revision, syncing)
