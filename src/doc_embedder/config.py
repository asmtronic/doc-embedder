"""Configuración del pipeline.

Los valores se leen de variables de entorno (prefijo ``DOC_EMBEDDER_``) o de un
fichero ``.env`` en el directorio de trabajo, y pueden sobrescribirse desde la CLI.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_PREFIX = "DOC_EMBEDDER_"


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Carga un ``.env`` simple (KEY=VALUE) sin pisar variables ya definidas."""
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _env(name: str, default: str) -> str:
    return os.environ.get(ENV_PREFIX + name, default)


def _env_int(name: str, default: int) -> int:
    return int(_env(name, str(default)))


def _env_list(name: str, default: str) -> list[str]:
    return [item.strip() for item in _env(name, default).split(",") if item.strip()]


@dataclass
class Settings:
    documents_dir: Path = Path("data/documents")
    state_db: Path = Path("data/state.db")
    log_file: Path = Path("logs/doc-embedder.log")
    log_level: str = "INFO"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    collection: str = "workspace"

    embedding_model: str = "nomic-ai/nomic-embed-text-v1.5"
    # Dispositivos torch, uno por hilo de embedding: "cuda:0,cuda:1", "cpu" o "auto".
    devices: list[str] = field(default_factory=lambda: ["auto"])

    chunk_size: int = 1000
    chunk_overlap: int = 200
    batch_size: int = 100  # chunks por llamada al modelo / upsert
    load_workers: int = 8  # hilos de lectura y troceado de ficheros
    max_queue: int = 64  # ficheros cargados pendientes de embedding (backpressure)

    @classmethod
    def from_env(cls) -> Settings:
        _load_dotenv()
        d = cls()
        return cls(
            documents_dir=Path(_env("DOCUMENTS_DIR", str(d.documents_dir))),
            state_db=Path(_env("STATE_DB", str(d.state_db))),
            log_file=Path(_env("LOG_FILE", str(d.log_file))),
            log_level=_env("LOG_LEVEL", d.log_level).upper(),
            qdrant_url=_env("QDRANT_URL", d.qdrant_url),
            qdrant_api_key=_env("QDRANT_API_KEY", "") or None,
            collection=_env("COLLECTION", d.collection),
            embedding_model=_env("EMBEDDING_MODEL", d.embedding_model),
            devices=_env_list("DEVICES", "auto"),
            chunk_size=_env_int("CHUNK_SIZE", d.chunk_size),
            chunk_overlap=_env_int("CHUNK_OVERLAP", d.chunk_overlap),
            batch_size=_env_int("BATCH_SIZE", d.batch_size),
            load_workers=_env_int("LOAD_WORKERS", d.load_workers),
            max_queue=_env_int("MAX_QUEUE", d.max_queue),
        )
