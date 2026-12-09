from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterator

import pandas as pd

from app.core.config import get_settings
from app.services.chunker import chunk_record, record_identifier
from app.services.embeddings import get_embedding_service
from app.services.vector_store import get_vector_store

logger = logging.getLogger(__name__)
EXCLUDED_JURISDICTION_MARKERS = ("السعود",)


def _is_excluded_record(row: dict) -> bool:
    law_name = " ".join(str(row.get("law_name") or "").split())
    return any(marker in law_name for marker in EXCLUDED_JURISDICTION_MARKERS)


def load_records(source: str | Path) -> list[dict]:
    path = Path(source)
    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
                if isinstance(item, dict):
                    records.append(item)
        return records
    if suffix == ".parquet":
        frame = pd.read_parquet(path)
        return frame.to_dict(orient="records")
    raise ValueError(f"Unsupported dataset format: {suffix}. Use .jsonl or .parquet.")


def ingest(source: str | Path, reset: bool = False) -> dict:
    settings = get_settings()
    records = load_records(source)
    embedder = get_embedding_service()
    store = get_vector_store()
    from app.services.bm25_store import get_bm25_store

    bm25_store = get_bm25_store()
    sync_marker = bm25_store.sync_marker
    sync_marker.parent.mkdir(parents=True, exist_ok=True)
    sync_marker.write_text("ingestion in progress", encoding="utf-8")
    if reset:
        store.reset()

    total_chunks = 0
    skipped_existing_chunks = 0
    skipped_unstructured_records = 0
    excluded_records = 0
    stale_record_ids = []
    excluded_law_names = set()
    batch_size = 96
    batch = []
    existing_chunk_ids = store.existing_chunk_ids()
    for index, row in enumerate(records):
        if _is_excluded_record(row):
            excluded_records += 1
            stale_record_ids.append(record_identifier(row, index))
            law_name = str(row.get("law_name") or "").strip()
            if law_name:
                excluded_law_names.add(law_name)
            continue
        chunks = chunk_record(
            row=row,
            row_index=index,
            tokenizer=embedder.tokenizer,
            max_tokens=settings.chunk_max_tokens,
        )
        if not chunks and str(row.get("text") or "").strip():
            skipped_unstructured_records += 1
            stale_record_ids.append(record_identifier(row, index))
        for chunk in chunks:
            if chunk.id in existing_chunk_ids:
                skipped_existing_chunks += 1
                continue
            batch.append(chunk)
            # IDs are marked only for this process and are safe to mark before
            # the remote request; a crash loses the in-memory set and a rerun
            # will discover persisted IDs again from Chroma.
            existing_chunk_ids.add(chunk.id)
            if len(batch) >= batch_size:
                vectors = embedder.embed_passages([c.text for c in batch])
                store.add_chunks(batch, vectors, batch_size=batch_size)
                total_chunks += len(batch)
                logger.info("Indexed %s chunks", total_chunks)
                batch = []
    if batch:
        vectors = embedder.embed_passages([c.text for c in batch])
        store.add_chunks(batch, vectors, batch_size=batch_size)
        total_chunks += len(batch)

    # Remove chunks left by the old whole-record fallback before rebuilding BM25.
    store.delete_records(stale_record_ids)
    store.delete_by_law_names(sorted(excluded_law_names))
    # Do not keep a rollback snapshot that would restore excluded or unstructured
    # records into the searchable knowledge base.
    bm25_count = bm25_store.rebuild_from_chroma(
        preserve_previous=not bool(stale_record_ids)
    )
    sync_marker.unlink(missing_ok=True)

    report = {
        "source": str(source),
        "records": len(records),
        "records_excluded_by_policy": excluded_records,
        "records_skipped_without_structure": skipped_unstructured_records,
        "chunks_indexed_this_run": total_chunks,
        "chunks_skipped_already_indexed": skipped_existing_chunks,
        "collection_count": store.collection.count(),
        "bm25_chunks_indexed": bm25_count,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "chunk_max_tokens": settings.chunk_max_tokens,
        "note": "Dataset provenance/currentness is not verified by ingestion.",
    }
    report_path = Path("data/ingestion_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
