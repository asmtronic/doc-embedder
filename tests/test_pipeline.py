from doc_embedder.pipeline import Ingestor


def _count(store, source=None):
    from qdrant_client.http import models as qm

    flt = None
    if source:
        flt = qm.Filter(must=[qm.FieldCondition(key="source", match=qm.MatchValue(value=source))])
    return store.client.count(store.collection, count_filter=flt, exact=True).count


def _write(path, n):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(f"Sección {i}. " + "texto " * 25 for i in range(n)), "utf-8")


def test_incremental_ingest(settings, store, state, embedder, docs_dir):
    _write(docs_dir / "a.txt", 5)
    _write(docs_dir / "sub" / "b.md", 3)
    (docs_dir / "ignorado.xyz").write_text("x")
    (docs_dir / "vacio.txt").write_text("")

    ing = Ingestor(settings, [embedder], store, state)
    stats = ing.run(progress=False)
    assert (stats.discovered, stats.indexed, stats.failed) == (3, 3, 0)
    total = _count(store)
    assert total == stats.chunks > 0
    assert state.paths() == {"a.txt", "sub/b.md", "vacio.txt"}

    # Segunda pasada sin cambios: no se recalcula nada.
    calls = embedder.calls
    stats = ing.run(progress=False)
    assert (stats.skipped, stats.indexed) == (3, 0)
    assert embedder.calls == calls
    assert _count(store) == total

    # Modificar un fichero reemplaza sus chunks; borrar otro los elimina.
    before_b = _count(store, "sub/b.md")
    _write(docs_dir / "a.txt", 1)
    (docs_dir / "sub" / "b.md").unlink()
    stats = ing.run(progress=False)
    assert (stats.indexed, stats.removed, stats.skipped) == (1, 1, 1)
    assert _count(store, "sub/b.md") == 0
    assert 0 < _count(store) == _count(store, "a.txt") < total - before_b
    assert state.paths() == {"a.txt", "vacio.txt"}


def test_multiple_embedders_and_recreate(settings, store, state, docs_dir):
    from conftest import FakeEmbedder

    for i in range(12):
        _write(docs_dir / f"f{i}.txt", 2)
    embedders = [FakeEmbedder(), FakeEmbedder()]
    ing = Ingestor(settings, embedders, store, state)
    stats = ing.run(progress=False)
    assert stats.indexed == 12
    n = _count(store)

    stats = ing.run(recreate=True, progress=False)
    assert stats.indexed == 12 and stats.skipped == 0
    assert _count(store) == n  # IDs deterministas, sin duplicados


def test_search_returns_payload(settings, store, state, embedder, docs_dir):
    _write(docs_dir / "a.txt", 2)
    Ingestor(settings, [embedder], store, state).run(progress=False)
    hits = store.search(embedder.embed_query("x"), limit=1)
    assert hits and hits[0].payload["source"] == "a.txt" and "text" in hits[0].payload
