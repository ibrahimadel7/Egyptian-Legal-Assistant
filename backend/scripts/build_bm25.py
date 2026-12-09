import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.bm25_store import get_bm25_store


if __name__ == "__main__":
    store = get_bm25_store()
    count = store.rebuild_from_chroma()
    print(json.dumps({
        "chunks_indexed": count,
        "index_path": str(store.path),
        "index_version": store.VERSION,
        "dataset_fingerprint": store.fingerprint,
    }, ensure_ascii=False, indent=2))
