from doc_embedder.hashing import hash_file


def test_hash_is_stable_and_content_based(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    a.write_bytes(b"hola" * 1_000_000)
    b.write_bytes(b"hola" * 1_000_000)
    c.write_bytes(b"adios")
    assert hash_file(a) == hash_file(b)
    assert hash_file(a) != hash_file(c)
    assert len(hash_file(c)) == 64
