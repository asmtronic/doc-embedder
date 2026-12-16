# Doc Embedder

A command-line tool that turns a folder of documents into a searchable knowledge base for RAG.
It extracts the text, splits it into chunks, computes embeddings on one or more GPUs and keeps
a [Qdrant](https://qdrant.tech/) collection in sync with the folder. Only files that changed
since the last run are processed again.

![Pipeline: documents, embeddings, vector database](docs/pipeline.svg)

## Features

| Stage | Tools | Details |
|-------|-------|---------|
| Ingestion | PyMuPDF, LangChain splitters | PDF (with page numbers), DOCX, TXT and Markdown. Optional OCR for PNG/JPG. Overlapping chunks |
| Embeddings | PyTorch, Hugging Face | `nomic-embed-text-v1.5` by default, mean pooling and L2 normalization. One worker thread per GPU, fed by several loader threads through a bounded queue |
| Vector store | Qdrant | Point IDs derived from `path + hash + chunk`, so re-running never duplicates points. Payload with `text`, `source`, `filename`, `page` |
| Incremental sync | BLAKE3, SQLite | Unchanged files are skipped, changed files have their chunks replaced and deleted files are removed from the collection |

If a batch fails, its files are retried one by one, so a single bad file doesn't stop the run.

## Install

Requires Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

# PyTorch with CUDA (pick the CUDA version that matches your driver):
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -e ".[dev]"                # add ",ocr" for images
```

OCR (`.[ocr]`) uses `unstructured` and also needs `tesseract` and `libGL`
(Debian/Ubuntu: `apt install tesseract-ocr libgl1`). Without it, images are skipped with a warning.

## Usage

```bash
cp .env.example .env                   # set QDRANT_URL, DEVICES...
docker compose up -d                   # local Qdrant (optional)

doc-embedder ingest data/documents     # incremental indexing
doc-embedder ingest --recreate -y      # drop the collection and index everything again
doc-embedder search "when does the contract expire?" -k 5
```

Useful `ingest` options: `--devices cuda:0,cuda:1`, `--batch-size`, `--load-workers`,
`--collection`, `--qdrant-url`, `--no-prune`. The log goes to `logs/doc-embedder.log`.

All settings can also be set with `DOC_EMBEDDER_*` environment variables (see [.env.example](.env.example)).

> With `nomic-embed-text` models the `search_document:` / `search_query:` prefixes the model
> expects are added automatically. To query the collection from another application, use the
> same model and the `search_query: ` prefix.

## Layout

```
src/doc_embedder/
  cli.py          CLI: ingest and search
  config.py       Settings (DOC_EMBEDDER_* variables / .env)
  pipeline.py     discover → load/split (N threads) → embed (1 thread per device) → Qdrant
  loaders.py      Text extraction per format, and chunking
  embeddings.py   Hugging Face model with mean pooling + L2 normalization
  store.py        Qdrant access
  state.py        Sync state (SQLite)
  hashing.py      BLAKE3 file hashes
tests/            Tests with an in-memory Qdrant and a fake embedder (no GPU needed)
scripts/          gpu_check.py: check that PyTorch sees the GPUs
```

## Development

```bash
pytest
ruff check . && ruff format .
python scripts/gpu_check.py
```

Code comments and CLI messages are in Spanish.

## Ideas

- More formats: ODT, PPTX, XLSX.
- OCR for scanned PDFs.

## License

[MIT](LICENSE)
