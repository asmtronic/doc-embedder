from doc_embedder.state import StateDB


def test_mark_get_remove(tmp_path):
    db = StateDB(tmp_path / "sub" / "state.db")
    assert db.get_hash("a.txt") is None
    db.mark_indexed("a.txt", "h1", 3)
    db.mark_indexed("a.txt", "h2", 5)
    db.mark_indexed("b.txt", "h3", 1)
    assert db.get_hash("a.txt") == "h2"
    assert db.paths() == {"a.txt", "b.txt"}
    db.remove("a.txt")
    assert db.paths() == {"b.txt"}
    db.clear()
    assert db.paths() == set()
    db.close()
