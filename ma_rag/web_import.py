import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple
from urllib.parse import urljoin, urldefrag, urlparse

import requests
from bs4 import BeautifulSoup
from readability import Document


BASE_DIR = Path(__file__).resolve().parent
CONSUME_DIR = BASE_DIR / "consume"


def ensure_consume_dir() -> None:
    CONSUME_DIR.mkdir(parents=True, exist_ok=True)


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-+", "-", value)
    value = value.strip("-")
    if not value:
        return "page"
    return value


def extract_main_text(html: str) -> str:
    doc = Document(html)
    content_html = doc.summary()
    soup = BeautifulSoup(content_html, "html.parser")
    text = soup.get_text(separator="\n")
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def make_filename(
    software: str,
    version: str,
    quelle: str,
    source: str,
    url: str,
) -> Path:
    parsed = urlparse(url)
    path = parsed.path or ""
    last = path.rstrip("/").split("/")[-1] or "index"
    slug = slugify(f"{source}-{last}")
    filename = f"{software}_{version}_{quelle}_{slug}.txt"
    target = CONSUME_DIR / filename
    if not target.exists():
        return target
    base = target.stem
    suffix = target.suffix
    counter = 1
    while True:
        alt = CONSUME_DIR / f"{base}-{counter}{suffix}"
        if not alt.exists():
            return alt
        counter += 1


def fetch_page(url: str) -> Tuple[str, List[str]]:
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    html = response.text
    text = extract_main_text(html)
    soup = BeautifulSoup(html, "html.parser")
    links: List[str] = []
    for a in soup.find_all("a", href=True):
        href = a.get("href")
        if not href:
            continue
        links.append(href)
    return text, links


def canonical_url(url: str) -> str:
    url, _ = urldefrag(url)
    return url


def should_follow(url: str, prefix: str) -> bool:
    return url.startswith(prefix)


def fetch_single(entry: Dict[str, Any]) -> List[Path]:
    software = entry["software"]
    version = entry["version"]
    quelle = entry["quelle"]
    source = entry.get("source", "web")
    url = entry["url"]

    text, _ = fetch_page(url)
    if not text.strip():
        raise ValueError(f"No text extracted from {url}")

    target = make_filename(software, version, quelle, source, url)
    target.write_text(text, encoding="utf-8")

    return [target]


def crawl_entry(entry: Dict[str, Any], max_pages: int, max_depth: int) -> List[Path]:
    software = entry["software"]
    version = entry["version"]
    quelle = entry["quelle"]
    source = entry.get("source", "web")
    start_url = entry["url"]
    prefix = entry.get("crawl_prefix") or start_url

    visited: Set[str] = set()
    queue: List[Tuple[str, int]] = [(start_url, 0)]
    aggregated_parts: List[str] = []

    while queue and len(visited) < max_pages:
        current_url, depth = queue.pop(0)
        current_url = canonical_url(current_url)
        if current_url in visited:
            continue
        visited.add(current_url)

        try:
            text, raw_links = fetch_page(current_url)
        except Exception as exc:
            print(f"Error fetching {current_url}: {exc}")
            continue

        if text.strip():
            header = f"### Source: {current_url}\n"
            aggregated_parts.append(header + "\n" + text)
            print(f"Fetched content from {current_url}")

        if depth >= max_depth:
            continue

        for href in raw_links:
            absolute = urljoin(current_url, href)
            absolute = canonical_url(absolute)
            if absolute in visited:
                continue
            if not should_follow(absolute, prefix):
                continue
            if len(visited) + len(queue) >= max_pages:
                break
            queue.append((absolute, depth + 1))

    if not aggregated_parts:
        return []

    combined = "\n\n\n".join(aggregated_parts)
    target = make_filename(software, version, quelle, source, start_url)
    target.write_text(combined, encoding="utf-8")
    print(f"Saved aggregated file {target.name} for {software} {version}")

    return [target]


def import_from_manifest(manifest_path: Path) -> List[Path]:
    ensure_consume_dir()

    with manifest_path.open("r", encoding="utf-8") as f:
        entries: List[Dict[str, Any]] = json.load(f)

    max_pages_default = int(os.environ.get("RAG_CRAWL_MAX_PAGES", "50"))
    max_depth_default = int(os.environ.get("RAG_CRAWL_MAX_DEPTH", "2"))

    created: List[Path] = []
    manifest_modified = False

    for entry in entries:
        if entry.get("crawled"):
            print(f"Skipping {entry.get('url')}: crawled flag is true")
            continue

        crawl = bool(entry.get("crawl", False))
        try:
            if crawl:
                max_pages = int(entry.get("max_pages", max_pages_default))
                max_depth = int(entry.get("max_depth", max_depth_default))
                paths = crawl_entry(entry, max_pages=max_pages, max_depth=max_depth)
            else:
                paths = fetch_single(entry)

            if paths:
                entry["crawled"] = True
                manifest_modified = True
                for p in paths:
                    print(f"Saved {p.name} for {entry['software']} {entry['version']}")
                    created.append(p)
        except Exception as exc:
            print(f"Error processing entry {entry.get('url')}: {exc}")

    if manifest_modified:
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)

    return created


def main() -> None:
    manifest_env = os.environ.get("RAG_WEB_MANIFEST", "web_docs.json")
    manifest_path = Path(manifest_env)
    import_from_manifest(manifest_path)


if __name__ == "__main__":
    main()
