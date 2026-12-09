from types import SimpleNamespace

from app.services import bm25_store


def test_search_picks_up_index_after_build_and_replacement(tmp_path, monkeypatch):
    path = tmp_path / "index.pkl"
    monkeypatch.setattr(bm25_store, "get_settings", lambda: SimpleNamespace(bm25_index_path=str(path)))
    chunks = [
        {"id": "1", "text": "عقد العمل"},
        {"id": "2", "text": "نفقة الزوجة"},
        {"id": "3", "text": "حكم المحكمة"},
    ]
    monkeypatch.setattr(bm25_store, "get_vector_store", lambda: SimpleNamespace(get_all_chunks=lambda: chunks))

    assert not bm25_store.get_bm25_store().available
    builder = bm25_store.BM25Store(path)
    builder.rebuild_from_chroma()
    first = bm25_store.get_bm25_store()
    assert [item["id"] for item in first.search("نَفَقَة", 5)] == ["2"]
    assert bm25_store.get_bm25_store() is first

    builder.sync_marker.touch()
    assert not bm25_store.get_bm25_store().available
    builder.sync_marker.unlink()
    assert bm25_store.get_bm25_store().available

    chunks[1] = {"id": "4", "text": "نفقة الأطفال"}
    builder.rebuild_from_chroma()
    assert [item["id"] for item in bm25_store.get_bm25_store().search("نفقة", 5)] == ["4"]
