import os
from pathlib import Path
from typing import Optional, Tuple, List, Dict, Any

from .chunking import chunk_text
from .embeddings import embed_texts
from .schema import build_metadata
from .store import add_documents
from .loader import load_text_from_path


BASE_DIR = Path(__file__).resolve().parent
CONSUME_DIR = BASE_DIR / "consume"
COMPLETE_DIR = CONSUME_DIR / "complete"


def ensure_directories() -> None:
    CONSUME_DIR.mkdir(parents=True, exist_ok=True)
    COMPLETE_DIR.mkdir(parents=True, exist_ok=True)


def resolve_chunk_params(
    max_chars: Optional[int],
    overlap: Optional[int],
) -> Tuple[int, int]:
    if max_chars is None:
        max_chars_str = os.getenv("RAG_CHUNK_SIZE", "1000")
        max_chars = int(max_chars_str)
    if overlap is None:
        overlap_str = os.getenv("RAG_CHUNK_OVERLAP", "200")
        overlap = int(overlap_str)
    return max_chars, overlap


def parse_filename(path: Path) -> Tuple[str, str, str, str]:
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 3:
        raise ValueError(f"Filename must be at least software_version_quelle: {path.name}")
    software = parts[0]
    version = parts[1]
    quelle = parts[2]
    if len(parts) > 3:
        source = "_".join(parts[3:])
    else:
        source = stem
    return software, version, quelle, source


def ingest_file_for_software(
    path: Path,
    software: str,
    version: str,
    quelle: str,
    source: Optional[str] = None,
    language: str = "en",
    os_name: str = "any",
    is_official: bool = False,
    max_chars: Optional[int] = None,
    overlap: Optional[int] = None,
    embedding_model: Optional[str] = None,
) -> int:
    if not path.is_file():
        raise FileNotFoundError(f"File does not exist: {path}")

    if source is None:
        source = path.name

    max_chars_resolved, overlap_resolved = resolve_chunk_params(
        max_chars=max_chars,
        overlap=overlap,
    )

    text = load_text_from_path(path)
    if not text.strip():
        raise ValueError("No text extracted from file")

    chunks = chunk_text(text=text, max_chars=max_chars_resolved, overlap=overlap_resolved)
    if not chunks:
        raise ValueError("No chunks produced from file")

    embeddings = embed_texts(texts=chunks, model=embedding_model)

    metadatas: List[Dict[str, Any]] = []
    for index in range(len(chunks)):
        metadata = build_metadata(
            software=software,
            version=version,
            quelle=quelle,
            source=source,
            section="",
            chunk_index=index,
            tags="",
            language=language,
            os=os_name,
            is_official=is_official,
        )
        metadatas.append(metadata)

    add_documents(
        contents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return len(chunks)


def ingest_inbox() -> None:
    ensure_directories()

    for entry in CONSUME_DIR.iterdir():
        if entry.is_dir():
            continue
        if entry.suffix.lower() not in (".txt", ".md", ".pdf"):
            print(f"Skipping {entry.name}: unsupported extension {entry.suffix}")
            continue

        try:
            software, version, quelle, source = parse_filename(entry)
        except ValueError as exc:
            print(f"Skipping {entry.name}: {exc}")
            continue

        is_official = quelle.lower() in ("documentation", "docs", "official")

        try:
            ingested_chunks = ingest_file_for_software(
                path=entry,
                software=software,
                version=version,
                quelle=quelle,
                source=source,
                language="en",
                os_name="any",
                is_official=is_official,
                max_chars=None,
                overlap=None,
                embedding_model=None,
            )
            print(f"Ingested {ingested_chunks} chunks from {entry.name}")
        except Exception as exc:
            print(f"Error ingesting {entry.name}: {exc}")
            continue

        if ingested_chunks <= 0:
            print(f"No chunks ingested from {entry.name}, keeping file in consume directory")
            continue

        target = COMPLETE_DIR / entry.name
        if target.exists():
            target.unlink()
        entry.rename(target)


def main() -> None:
    ingest_inbox()


if __name__ == "__main__":
    main()