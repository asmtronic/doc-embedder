"""Línea de comandos: ``doc-embedder ingest`` y ``doc-embedder search``."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import Settings


def _setup_logging(settings: Settings) -> None:
    settings.log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(settings.log_file, encoding="utf-8")
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(logging.WARNING)
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s",
        handlers=[file_handler, console],
    )
    # Librerías muy ruidosas en INFO.
    for noisy in ("httpx", "transformers", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _build_embedders(settings: Settings):
    from .embeddings import HFEmbedder, resolve_devices

    devices = resolve_devices(settings.devices)
    print(f"Cargando {settings.embedding_model} en: {', '.join(devices)}")
    return [HFEmbedder(settings.embedding_model, device=d) for d in devices]


def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from .pipeline import Ingestor
    from .state import StateDB
    from .store import VectorStore

    if not settings.documents_dir.is_dir():
        print(f"No existe el directorio de documentos: {settings.documents_dir}", file=sys.stderr)
        return 2
    if args.recreate and not args.yes:
        answer = input(f"¿Borrar y recrear la colección '{settings.collection}'? [s/N] ")
        if answer.strip().lower() not in ("s", "si", "sí", "y", "yes"):
            return 1

    store = VectorStore.connect(settings.qdrant_url, settings.collection, settings.qdrant_api_key)
    state = StateDB(settings.state_db)
    try:
        ingestor = Ingestor(settings, _build_embedders(settings), store, state)
        stats = ingestor.run(recreate=args.recreate, prune=not args.no_prune)
    finally:
        state.close()
    print(stats.summary())
    return 1 if stats.failed else 0


def cmd_search(settings: Settings, args: argparse.Namespace) -> int:
    from .embeddings import HFEmbedder, resolve_devices
    from .store import VectorStore

    store = VectorStore.connect(settings.qdrant_url, settings.collection, settings.qdrant_api_key)
    embedder = HFEmbedder(settings.embedding_model, device=resolve_devices(settings.devices)[0])
    for hit in store.search(embedder.embed_query(args.query), limit=args.limit):
        p = hit.payload or {}
        page = f" p.{p['page'] + 1}" if "page" in p else ""
        snippet = " ".join(str(p.get("text", "")).split())[:200]
        print(f"{hit.score:.3f}  {p.get('source')}{page}\n       {snippet}\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="doc-embedder", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--qdrant-url", help="URL de Qdrant (DOC_EMBEDDER_QDRANT_URL)")
    common.add_argument("--collection", help="Colección de Qdrant (DOC_EMBEDDER_COLLECTION)")
    common.add_argument(
        "--devices", help="p.ej. cuda:0,cuda:1 | cpu | auto (DOC_EMBEDDER_DEVICES)"
    )
    common.add_argument("--log-level", help="DEBUG, INFO, WARNING... (DOC_EMBEDDER_LOG_LEVEL)")

    sub = parser.add_subparsers(dest="command", required=True)

    ingest = sub.add_parser("ingest", parents=[common], help="Indexa (incrementalmente) documentos")
    ingest.add_argument("documents_dir", nargs="?", type=Path, help="Directorio de documentos")
    ingest.add_argument("--recreate", action="store_true", help="Borra la colección y reindexa todo")
    ingest.add_argument("-y", "--yes", action="store_true", help="No pedir confirmación")
    ingest.add_argument(
        "--no-prune", action="store_true", help="No eliminar de Qdrant ficheros ya borrados"
    )
    ingest.add_argument("--batch-size", type=int, help="Chunks por lote de embedding")
    ingest.add_argument("--load-workers", type=int, help="Hilos de carga de ficheros")
    ingest.set_defaults(func=cmd_ingest)

    search = sub.add_parser("search", parents=[common], help="Consulta semántica de prueba")
    search.add_argument("query")
    search.add_argument("-k", "--limit", type=int, default=5)
    search.set_defaults(func=cmd_search)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    overrides = {
        "documents_dir": getattr(args, "documents_dir", None),
        "qdrant_url": args.qdrant_url,
        "collection": args.collection,
        "devices": args.devices.split(",") if args.devices else None,
        "log_level": args.log_level.upper() if args.log_level else None,
        "batch_size": getattr(args, "batch_size", None),
        "load_workers": getattr(args, "load_workers", None),
    }
    for name, value in overrides.items():
        if value is not None:
            setattr(settings, name, value)
    _setup_logging(settings)
    try:
        return args.func(settings, args)
    except KeyboardInterrupt:
        print("Interrumpido", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
