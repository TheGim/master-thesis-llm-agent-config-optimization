import os
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import chromadb

from .schema import DocMetadata


_CHROMA_CLIENT: Optional[chromadb.PersistentClient] = None
_CHROMA_COLLECTION = None

_BASE_DIR = Path(__file__).resolve().parent
DEFAULT_CHROMA_DIR = os.environ.get("CHROMA_DIR", str(_BASE_DIR / "chroma_db"))
DEFAULT_COLLECTION_NAME = os.environ.get("CHROMA_COLLECTION", "software_docs")


def get_chroma_client() -> chromadb.PersistentClient:
    global _CHROMA_CLIENT

    if _CHROMA_CLIENT is not None:
        return _CHROMA_CLIENT

    os.makedirs(DEFAULT_CHROMA_DIR, exist_ok=True)
    _CHROMA_CLIENT = chromadb.PersistentClient(path=DEFAULT_CHROMA_DIR)
    return _CHROMA_CLIENT


def get_docs_collection():
    global _CHROMA_COLLECTION

    if _CHROMA_COLLECTION is not None:
        return _CHROMA_COLLECTION

    client = get_chroma_client()
    _CHROMA_COLLECTION = client.get_or_create_collection(
        name=DEFAULT_COLLECTION_NAME,
        metadata={"description": "LLM-ready documentation chunks for configurable software systems"},
    )
    return _CHROMA_COLLECTION


def add_documents(
    contents: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    metadatas: Sequence[DocMetadata],
    ids: Optional[Sequence[str]] = None,
) -> None:
    if len(contents) != len(embeddings) or len(contents) != len(metadatas):
        raise ValueError("contents, embeddings and metadatas must have the same length")

    collection = get_docs_collection()

    if ids is None:
        ids = [str(uuid.uuid4()) for _ in contents]

    collection.add(
        ids=list(ids),
        documents=list(contents),
        embeddings=[list(e) for e in embeddings],
        metadatas=[dict(m) for m in metadatas],
    )