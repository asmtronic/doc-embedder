import hashlib

import pytest
from qdrant_client import QdrantClient

from doc_embedder.config import Settings
from doc_embedder.state import StateDB
from doc_embedder.store import VectorStore


class FakeEmbedder:
    """Embedder determinista sin modelo: vector a partir del hash del texto."""

    dimension = 8

    def __init__(self):
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [b / 255 + 0.01 for b in digest[: self.dimension]]

    def embed_documents(self, texts):
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    return d


@pytest.fixture
def settings(docs_dir, tmp_path):
    return Settings(
        documents_dir=docs_dir,
        state_db=tmp_path / "state.db",
        chunk_size=200,
        chunk_overlap=20,
        batch_size=4,
        load_workers=2,
        max_queue=4,
    )


@pytest.fixture
def store():
    return VectorStore(QdrantClient(":memory:"), "test")


@pytest.fixture
def state(settings):
    db = StateDB(settings.state_db)
    yield db
    db.close()


@pytest.fixture
def embedder():
    return FakeEmbedder()
