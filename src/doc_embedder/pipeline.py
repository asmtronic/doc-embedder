"""Pipeline de ingesta.

descubrir → cargar/trocear (N hilos) → embedding (1 hilo por dispositivo) → Qdrant
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from tqdm import tqdm

from .config import Settings
from .embeddings import Embedder
from .hashing import hash_file
from .loaders import Chunk, Chunker, UnsupportedFile, is_supported, load_pages
from .state import StateDB
from .store import VectorStore

log = logging.getLogger(__name__)

_DONE = object()  # centinela de fin de cola


@dataclass
class FileJob:
    source: str  # ruta relativa a documents_dir, en formato POSIX
    blake3: str
    chunks: list[Chunk]
    previously_indexed: bool


@dataclass
class Stats:
    discovered: int = 0
    skipped: int = 0
    indexed: int = 0
    failed: int = 0
    removed: int = 0
    chunks: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(self, **counts: int) -> None:
        with self._lock:
            for name, value in counts.items():
                setattr(self, name, getattr(self, name) + value)

    def summary(self) -> str:
        return (
            f"descubiertos={self.discovered} indexados={self.indexed} "
            f"sin cambios={self.skipped} eliminados={self.removed} "
            f"fallidos={self.failed} chunks={self.chunks}"
        )


def discover(root: Path) -> list[Path]:
    """Ficheros regulares soportados bajo ``root`` (sin seguir symlinks)."""
    return sorted(
        p for p in root.rglob("*") if p.is_file() and not p.is_symlink() and is_supported(p)
    )


class Ingestor:
    def __init__(
        self,
        settings: Settings,
        embedders: list[Embedder],
        store: VectorStore,
        state: StateDB,
    ):
        if not embedders:
            raise ValueError("Se necesita al menos un embedder")
        self.settings = settings
        self.embedders = embedders
        self.store = store
        self.state = state
        self.chunker = Chunker(settings.chunk_size, settings.chunk_overlap)
        self.root = settings.documents_dir.resolve()

    # -- API pública -------------------------------------------------------

    def run(self, recreate: bool = False, prune: bool = True, progress: bool = True) -> Stats:
        stats = Stats()
        self.store.ensure_collection(self.embedders[0].dimension, recreate=recreate)
        if recreate:
            self.state.clear()

        files = discover(self.root)
        stats.discovered = len(files)
        log.info("Encontrados %d ficheros soportados en %s", len(files), self.root)

        if prune:
            self._prune({self._source(p) for p in files}, stats)
        if not files:
            return stats

        jobs: queue.Queue = queue.Queue(maxsize=self.settings.max_queue)
        pbar = tqdm(total=len(files), desc="Indexando", unit="fich", disable=not progress)

        workers = [
            threading.Thread(
                target=self._embed_worker, args=(emb, jobs, stats, pbar), name=f"embed-{i}"
            )
            for i, emb in enumerate(self.embedders)
        ]
        for w in workers:
            w.start()
        try:
            with ThreadPoolExecutor(self.settings.load_workers, thread_name_prefix="load") as pool:
                for _ in pool.map(lambda p: self._load(p, jobs, stats, pbar), files):
                    pass
        finally:
            for _ in workers:
                jobs.put(_DONE)
            for w in workers:
                w.join()
            pbar.close()

        log.info("Ingesta terminada: %s", stats.summary())
        return stats

    # -- Etapas --------------------------------------------------------------

    def _source(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def _prune(self, present: set[str], stats: Stats) -> None:
        for source in sorted(self.state.paths() - present):
            try:
                self.store.delete_source(source)
                self.state.remove(source)
                stats.add(removed=1)
                log.info("Eliminado de la colección (ya no existe): %s", source)
            except Exception:
                log.exception("No se pudo eliminar %s", source)

    def _load(self, path: Path, jobs: queue.Queue, stats: Stats, pbar: tqdm) -> None:
        source = self._source(path)
        try:
            digest = hash_file(path)
            previous = self.state.get_hash(source)
            if previous == digest:
                stats.add(skipped=1)
                pbar.update()
                return
            pages = load_pages(path)
            meta = {"source": source, "filename": path.name, "blake3": digest}
            chunks = self.chunker.split(pages, meta)
            if not chunks:
                log.warning("Sin texto extraíble: %s", source)
            jobs.put(FileJob(source, digest, chunks, previous is not None))
        except UnsupportedFile as e:
            log.warning("No procesado %s: %s", source, e)
            stats.add(failed=1)
            pbar.update()
        except Exception:
            log.exception("Error cargando %s", source)
            stats.add(failed=1)
            pbar.update()

    def _embed_worker(
        self, embedder: Embedder, jobs: queue.Queue, stats: Stats, pbar: tqdm
    ) -> None:
        pending: list[FileJob] = []
        pending_chunks = 0
        while True:
            try:
                item = jobs.get(timeout=1)
            except queue.Empty:
                item = None  # sin trabajo nuevo: vaciar lo acumulado
            if isinstance(item, FileJob):
                pending.append(item)
                pending_chunks += len(item.chunks)
                if pending_chunks < self.settings.batch_size:
                    continue
            if pending:
                self._flush(embedder, pending, stats, pbar)
                pending, pending_chunks = [], 0
            if item is _DONE:
                return

    def _flush(
        self, embedder: Embedder, batch: list[FileJob], stats: Stats, pbar: tqdm
    ) -> None:
        try:
            self._index(embedder, batch)
            ok, failed = batch, []
        except Exception:
            # Reintentar fichero a fichero para aislar el que falla.
            log.warning("Fallo en lote de %d ficheros; reintentando uno a uno", len(batch))
            ok, failed = [], []
            for job in batch:
                try:
                    self._index(embedder, [job])
                    ok.append(job)
                except Exception:
                    log.exception("Error indexando %s", job.source)
                    failed.append(job)
        stats.add(
            indexed=len(ok), failed=len(failed), chunks=sum(len(j.chunks) for j in ok)
        )
        pbar.update(len(batch))

    def _index(self, embedder: Embedder, batch: list[FileJob]) -> None:
        chunks = [c for job in batch for c in job.chunks]
        vectors: list[list[float]] = []
        for start in _ranges(len(chunks), self.settings.batch_size):
            vectors.extend(embedder.embed_documents([c.text for c in chunks[start]]))
        for job in batch:
            if job.previously_indexed:
                self.store.delete_source(job.source)
        if chunks:
            self.store.upsert(vectors, [c.metadata | {"text": c.text} for c in chunks])
        for job in batch:
            self.state.mark_indexed(job.source, job.blake3, len(job.chunks))


def _ranges(total: int, size: int) -> Iterable[slice]:
    for start in range(0, total, size):
        yield slice(start, start + size)
