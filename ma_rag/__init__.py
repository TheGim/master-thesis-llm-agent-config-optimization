# Public RAG API surface:
# - get_chroma_client: configured Chroma client instance
# - get_docs_collection: documents/embeddings collection handle
# - add_documents: stores chunked documents and their embeddings
# - retrieve: semantic retrieval over stored documents for a given query

from .store import (
    get_chroma_client,
    get_docs_collection,
    add_documents,
)
from .retrieve import retrieve

__all__ = [
    "get_chroma_client",
    "get_docs_collection",
    "add_documents",
    "retrieve",
]