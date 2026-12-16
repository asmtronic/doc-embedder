"""Modelos de embedding."""

from __future__ import annotations

from typing import Protocol


class Embedder(Protocol):
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def resolve_devices(devices: list[str]) -> list[str]:
    """Expande ``auto`` a todas las GPUs CUDA disponibles, o a ``cpu`` si no hay."""
    if devices != ["auto"]:
        return devices
    import torch

    n = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return [f"cuda:{i}" for i in range(n)] or ["cpu"]


class HFEmbedder:
    """Embeddings con un modelo de Hugging Face, mean pooling y normalización L2.

    Los modelos nomic-embed requieren un prefijo de tarea distinto para documentos
    y consultas; se aplica automáticamente cuando el nombre del modelo lo indica.
    """

    def __init__(self, model_name: str, device: str = "cpu", max_length: int = 8192):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self._torch = torch
        self.device = torch.device(device)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(self.device)
        self.model.eval()
        self.dimension = int(self.model.config.hidden_size)
        nomic = "nomic-embed-text" in model_name
        self.doc_prefix = "search_document: " if nomic else ""
        self.query_prefix = "search_query: " if nomic else ""

    def _embed(self, texts: list[str]) -> list[list[float]]:
        torch = self._torch
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)
        with torch.inference_mode():
            hidden = self.model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return pooled.cpu().tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.doc_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]
