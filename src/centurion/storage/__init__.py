from .base import VectorStore
from .memory import MemoryVectorStore


def get_vector_store() -> VectorStore:
    from ..config import get_settings

    kind = get_settings().vector_store
    if kind == "pgvector":
        from .pgvector_store import PgVectorStore

        return PgVectorStore()
    if kind == "qdrant":
        from .qdrant_store import QdrantStore

        return QdrantStore()
    return MemoryVectorStore(path=get_settings().memory_store_path or None)


__all__ = ["VectorStore", "MemoryVectorStore", "get_vector_store"]
