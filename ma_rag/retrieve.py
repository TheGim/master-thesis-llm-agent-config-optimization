from typing import Any, Dict, List, Optional, Sequence

from .embeddings import embed_texts
from .store import get_docs_collection


def _build_where_filter(
    software: Optional[str],
    version: Optional[str],
    quelle: Optional[str],
    extra_where: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    clauses: List[Dict[str, Any]] = []

    if software is not None:
        clauses.append({"software": software})
    if version is not None:
        clauses.append({"version": version})
    if quelle is not None:
        clauses.append({"quelle": quelle})
    if extra_where:
        for key, value in extra_where.items():
            clauses.append({key: value})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def retrieve(
    query: str,
    n_results: int = 5,
    software: Optional[str] = None,
    version: Optional[str] = None,
    quelle: Optional[str] = None,
    embedding_model: Optional[str] = None,
    extra_where: Optional[Dict[str, Any]] = None,
    include: Optional[Sequence[str]] = None,
) -> Dict[str, List[Any]]:
    model = embedding_model or "text-embedding-3-small"

    embeddings = embed_texts(texts=[query], model=model)
    if not embeddings:
        raise ValueError("No embedding returned for query")
    query_embedding = embeddings[0]

    collection = get_docs_collection()
    where = _build_where_filter(
        software=software,
        version=version,
        quelle=quelle,
        extra_where=extra_where,
    )

    if include is None:
        include = ["metadatas", "documents", "distances"]

    result = collection.query(
        query_embeddings=[list(query_embedding)],
        n_results=n_results,
        where=where,
        include=list(include),
    )
    return result