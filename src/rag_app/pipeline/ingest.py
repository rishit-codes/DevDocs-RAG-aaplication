from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from rag_app.core.models import NormalizedPage


def _normalize_text(soup: BeautifulSoup) -> tuple[str, str]:
    article = soup.find("article") or soup.find("main") or soup.body
    if article is None:
        return "", ""

    markdown_lines: list[str] = []
    plain_lines: list[str] = []
    for node in article.find_all(["h1", "h2", "h3", "p", "li", "code", "pre"]):
        text = node.get_text("\n", strip=True)
        if not text:
            continue

        if node.name in {"h1", "h2", "h3"}:
            level = {"h1": "#", "h2": "##", "h3": "###"}[node.name]
            markdown_lines.append(f"{level} {text}")
        elif node.name == "pre":
            markdown_lines.append(f"```python\n{text}\n```")
        else:
            markdown_lines.append(text)
        plain_lines.append(text)

    return "\n\n".join(markdown_lines).strip(), "\n".join(plain_lines).strip()


def _is_allowed_url(candidate: str, docs_root: str) -> bool:
    candidate_parts = urlparse(candidate)
    root_parts = urlparse(docs_root)
    if candidate_parts.netloc and candidate_parts.netloc != root_parts.netloc:
        return False
    return candidate.startswith(docs_root) or candidate.startswith("/")


def crawl_fastapi_docs(
    docs_root: str,
    raw_dir: Path,
    max_pages: int,
    timeout_seconds: int = 20,
) -> list[NormalizedPage]:
    session = requests.Session()
    queue = deque([docs_root])
    visited: set[str] = set()
    pages: list[NormalizedPage] = []

    while queue and len(pages) < max_pages:
        current = queue.popleft()
        absolute_url = urljoin(docs_root, current)
        if absolute_url in visited:
            continue
        visited.add(absolute_url)

        response = session.get(absolute_url, timeout=timeout_seconds)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        parsed = urlparse(absolute_url)
        slug = parsed.path.strip("/").replace("/", "__") or "index"
        raw_path = raw_dir / f"{slug}.html"
        raw_path.write_text(response.text, encoding="utf-8")

        title = (soup.title.string or "").strip() if soup.title else slug
        content_markdown, content_text = _normalize_text(soup)
        if content_markdown:
            pages.append(
                NormalizedPage(
                    source_url=absolute_url,
                    page_title=title,
                    content_markdown=content_markdown,
                    content_text=content_text,
                    crawled_at=datetime.now(timezone.utc),
                )
            )

        for anchor in soup.find_all("a", href=True):
            href = anchor["href"].split("#", maxsplit=1)[0]
            if not href:
                continue
            next_url = urljoin(absolute_url, href)
            if next_url not in visited and _is_allowed_url(next_url, docs_root):
                queue.append(next_url)

    return pages

