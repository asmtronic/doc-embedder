import pytest

from doc_embedder.loaders import Chunker, UnsupportedFile, is_supported, load_pages


def test_text_loader_handles_latin1(tmp_path):
    f = tmp_path / "notas.txt"
    f.write_bytes("añoranza".encode("latin-1"))
    assert load_pages(f)[0].text == "añoranza"


def test_unsupported(tmp_path):
    f = tmp_path / "x.xyz"
    f.write_text("x")
    assert not is_supported(f)
    with pytest.raises(UnsupportedFile):
        load_pages(f)


def test_chunker_numbers_chunks_and_keeps_metadata(tmp_path):
    f = tmp_path / "doc.md"
    f.write_text("\n\n".join(f"Párrafo {i} " + "palabra " * 20 for i in range(10)))
    chunks = Chunker(200, 20).split(load_pages(f), {"source": "doc.md"})
    assert len(chunks) > 1
    assert [c.metadata["chunk"] for c in chunks] == list(range(len(chunks)))
    assert all(c.metadata["source"] == "doc.md" for c in chunks)
    assert all(len(c.text) <= 200 for c in chunks)
