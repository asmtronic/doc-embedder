"""Acceso a Qdrant."""

from __future__ import annotations

import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

# Namespace fijo para IDs deterministas: reindexar el mismo chunk sobrescribe el punto.
_NAMESPACE = uuid.UUID("6f9c1f5e-6a43-4b8e-9a37-2f0d7f1f5b21")


def point_id(source: str, blake3: str, chunk: int) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{source}|{blake3}|{chunk}"))


class VectorStore:
    def __init__(self, client: QdrantClient, collection: str):
        self.client = client
        self.collection = collection

    @classmethod
    def connect(cls, url: str, collection: str, api_key: str | None = None) -> VectorStore:
        return cls(QdrantClient(url=url, api_key=api_key), collection)

    def ensure_collection(self, dimension: int, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection)
        if exists and recreate:
            self.client.delete_collection(self.collection)
            exists = False
        if not exists:
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=dimension, distance=qm.Distance.COSINE),
            )
            self.client.create_payload_index(
                self.collection, field_name="source", field_schema=qm.PayloadSchemaType.KEYWORD
            )
            return
        size = self.client.get_collection(self.collection).config.params.vectors.size
        if size != dimension:
            raise ValueError(
                f"La colección '{self.collection}' tiene vectores de tamaño {size}, "
                f"pero el modelo genera {dimension}. Usa --recreate u otra colección."
            )

    def upsert(self, vectors: list[list[float]], payloads: list[dict[str, Any]]) -> None:
        points = [
            qm.PointStruct(
                id=point_id(p["source"], p["blake3"], p["chunk"]),
                vector=v,
                payload=p,
            )
            for v, p in zip(vectors, payloads, strict=True)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def delete_source(self, source: str) -> None:
        self.client.delete(
            self.collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[qm.FieldCondition(key="source", match=qm.MatchValue(value=source))]
                )
            ),
            wait=True,
        )

    def search(self, vector: list[float], limit: int = 5) -> list[qm.ScoredPoint]:
        return self.client.query_points(
            self.collection, query=vector, limit=limit, with_payload=True
        ).points
