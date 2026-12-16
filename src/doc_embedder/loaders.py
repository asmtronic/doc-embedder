"""Extracción de texto por tipo de fichero y troceado en chunks."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Page:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any]


class UnsupportedFile(Exception):
    """El fichero no tiene un extractor asociado."""


def _load_pdf(path: Path) -> list[Page]:
    import pymupdf

    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                pages.append(Page(text, {"page": i}))
    return pages


def _load_docx(path: Path) -> list[Page]:
    import docx2txt

    return [Page(docx2txt.process(str(path)) or "")]


def _load_text(path: Path) -> list[Page]:
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return [Page(text)]


def _load_image(path: Path) -> list[Page]:
    # Dependencia opcional y pesada: pip install ".[ocr]" (+ tesseract y libGL en el sistema).
    try:
        from unstructured.partition.image import partition_image
    except ImportError as e:
        raise UnsupportedFile(f"OCR no disponible (instala el extra 'ocr'): {e}") from e
    elements = partition_image(filename=str(path))
    return [Page("\n\n".join(str(el) for el in elements))]


LOADERS: dict[str, Callable[[Path], list[Page]]] = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
    ".png": _load_image,
    ".jpg": _load_image,
    ".jpeg": _load_image,
}

SUPPORTED_EXTENSIONS = frozenset(LOADERS)


def is_supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def load_pages(path: Path) -> list[Page]:
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFile(str(path))
    return loader(path)


class Chunker:
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def split(self, pages: list[Page], base_metadata: dict[str, Any]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for page in pages:
            for text in self._splitter.split_text(page.text):
                if not text.strip():
                    continue
                meta = {**base_metadata, **page.metadata, "chunk": len(chunks)}
                chunks.append(Chunk(text, meta))
        return chunks
