from __future__ import annotations

from functools import lru_cache
from typing import Sequence
import logging
import time

import numpy as np
from openai import OpenAI
from openai import RateLimitError
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self) -> None:
        settings = get_settings()
        self.provider = settings.embedding_provider.strip().lower()
        self.model_name = settings.embedding_model
        self.batch_size = settings.embedding_batch_size
        self.model = None
        self.client = None

        if self.provider == "local":
            logger.info("Loading local embedding model %s on %s", self.model_name, settings.embedding_device)
            self.model = SentenceTransformer(
                self.model_name,
                device=settings.embedding_device,
            )
            # The default local E5-small model has a 256-token maximum input.
            self.model.max_seq_length = min(getattr(self.model, "max_seq_length", 256), 256)
        elif self.provider == "sovereigneg":
            if not settings.sovereigneg_api_key:
                raise RuntimeError(
                    "SOVEREIGNEG_API_KEY is missing. Add a rotated key to backend/.env "
                    "or set it in the backend process environment."
                )
            logger.info("Using SovereignEG embedding model %s", self.model_name)
            self.client = OpenAI(
                api_key=settings.sovereigneg_api_key,
                base_url=settings.sovereigneg_base_url,
            )
        else:
            raise RuntimeError(
                f"Unsupported EMBEDDING_PROVIDER: {settings.embedding_provider}. "
                "Use 'sovereigneg' or 'local'."
            )

    @property
    def tokenizer(self):
        # Remote model tokenization is handled by the provider. The chunker uses
        # its conservative whitespace fallback for remote embeddings.
        return self.model.tokenizer if self.model is not None else None

    def embed_passages(self, texts: Sequence[str]):
        if self.provider == "local":
            prefixed = [f"passage: {text}" for text in texts]
            return self.model.encode(
                prefixed,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        return self._embed_remote(texts)

    def embed_query(self, text: str):
        if self.provider == "local":
            vectors = self.model.encode(
                [f"query: {text}"],
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        else:
            instruction = get_settings().embedding_query_instruction.strip()
            instructed_query = f"Instruct: {instruction}\nQuery: {text}" if instruction else text
            vectors = self._embed_remote([instructed_query])
        return vectors[0]

    def _embed_remote(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start:start + self.batch_size])
            backoff = 1.0
            for attempt in range(10):
                try:
                    response = self.client.embeddings.create(
                        model=self.model_name,
                        input=batch,
                    )
                    break
                except RateLimitError as exc:
                    if attempt == 9:
                        raise
                    wait = max(backoff, float(getattr(exc, "retry_after", backoff)) or backoff)
                    logger.warning(
                        "SovereignEG rate-limited on batch %s; retrying in %.1fs (attempt %s/10)",
                        start, wait, attempt + 1,
                    )
                    time.sleep(wait)
                    backoff *= 2
            else:
                raise RuntimeError("SovereignEG embedding request repeatedly rate-limited.")
            items = sorted(response.data, key=lambda item: item.index)
            if len(items) != len(batch):
                raise RuntimeError(
                    f"Embedding provider returned {len(items)} vectors for {len(batch)} inputs."
                )
            vectors.extend(item.embedding for item in items)

        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise RuntimeError("Embedding provider returned a zero-length vector.")
        return matrix / norms


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
