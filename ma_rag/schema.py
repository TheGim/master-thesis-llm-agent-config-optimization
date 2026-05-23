from typing import Optional, TypedDict


class DocMetadata(TypedDict, total=False):
    software: str
    version: str
    quelle: str
    source: str
    section: str
    chunk_index: int
    tags: str
    language: str
    os: str
    is_official: bool


def build_metadata(
    software: str,
    version: str,
    quelle: str,
    source: str,
    section: str,
    chunk_index: int,
    tags: Optional[str] = None,
    language: Optional[str] = None,
    os: Optional[str] = None,
    is_official: Optional[bool] = None,
) -> DocMetadata:
    metadata: DocMetadata = {
        "software": software,
        "version": version,
        "quelle": quelle,
        "source": source,
        "section": section,
        "chunk_index": chunk_index,
    }

    if tags is not None:
        metadata["tags"] = tags
    if language is not None:
        metadata["language"] = language
    if os is not None:
        metadata["os"] = os
    if is_official is not None:
        metadata["is_official"] = is_official

    return metadata