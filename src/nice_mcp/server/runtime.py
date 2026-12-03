"""Stateless runtime corpus service."""

import logging
import re
import time
from dataclasses import dataclass
from pathlib import Path

from nice_mcp.config import RetrieverMode
from nice_mcp.contracts import (
    DocChunkOutput,
    GetDocChunksOutput,
    SearchDocsOutput,
    SearchResult,
)
from nice_mcp.corpus.models import DocChunk
from nice_mcp.corpus.snapshot import SnapshotManifest, load_snapshot
from nice_mcp.retrieval import Retriever, create_retriever

logger = logging.getLogger(__name__)

TERM = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*|\d+")
IDENTIFIER_SPLIT = re.compile(r"[._]+")
EXCERPT_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "my",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "you",
        "your",
    }
)


@dataclass(frozen=True)
class CorpusService:
    """Request-independent service over one immutable snapshot revision."""

    manifest: SnapshotManifest
    chunks: dict[str, DocChunk]
    retriever: Retriever

    @classmethod
    def load(
        cls,
        snapshot: Path,
        mode: RetrieverMode = RetrieverMode.BM25,
        *,
        dense_device: str = "auto",
        verify_components: bool = True,
    ) -> "CorpusService":
        """Load and validate all immutable process-level resources."""
        started = time.perf_counter()
        resolved = snapshot.resolve(strict=True)
        manifest, chunks = load_snapshot(resolved, verify_components=False)
        retriever = create_retriever(
            mode,
            resolved,
            manifest,
            dense_device=dense_device,
            verify_components=verify_components,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Loaded corpus snapshot %s (%d chunks, mode=%s, device=%s, verify=%s) in %.0fms",
            manifest.corpus_revision,
            len(chunks),
            mode.value,
            dense_device,
            verify_components,
            elapsed_ms,
        )
        return cls(manifest, {chunk.chunk_id: chunk for chunk in chunks}, retriever)

    def search(self, query: str, limit: int = 5) -> SearchDocsOutput:
        """Search without retaining any client or request state."""
        results = []
        for ranked in self.retriever.search(query, limit):
            chunk = self.chunks.get(ranked.chunk_id)
            if chunk is None:
                raise RuntimeError(f"retriever returned unknown chunk ID: {ranked.chunk_id}")
            results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    page_id=chunk.page_id,
                    title=chunk.title,
                    heading_path=list(chunk.heading_path),
                    canonical_url=chunk.canonical_url,
                    excerpt=make_excerpt(chunk.content_markdown, query),
                    previous_chunk_id=chunk.previous_chunk_id,
                    next_chunk_id=chunk.next_chunk_id,
                )
            )
        return SearchDocsOutput(query=query, corpus_revision=self.manifest.corpus_revision, results=results)

    def get_chunks(self, chunk_ids: list[str]) -> GetDocChunksOutput:
        """Fetch valid IDs in request order and report stale IDs separately."""
        chunks: list[DocChunkOutput] = []
        missing: list[str] = []
        for chunk_id in chunk_ids:
            chunk = self.chunks.get(chunk_id)
            if chunk is None:
                missing.append(chunk_id)
                continue
            chunks.append(
                DocChunkOutput(
                    chunk_id=chunk.chunk_id,
                    page_id=chunk.page_id,
                    title=chunk.title,
                    heading_path=list(chunk.heading_path),
                    canonical_url=chunk.canonical_url,
                    previous_chunk_id=chunk.previous_chunk_id,
                    next_chunk_id=chunk.next_chunk_id,
                    content_markdown=chunk.content_markdown,
                )
            )
        return GetDocChunksOutput(
            corpus_revision=self.manifest.corpus_revision, chunks=chunks, missing_chunk_ids=missing
        )


def _excerpt_terms(query: str) -> list[str]:
    """Extract deduplicated query terms, filtering stopwords when meaningful terms exist."""
    raw_terms: list[str] = []
    for term in TERM.findall(query):
        lowered = term.casefold()
        raw_terms.append(lowered)
        if "." in lowered or "_" in lowered:
            raw_terms.extend(part for part in IDENTIFIER_SPLIT.split(lowered) if len(part) >= 2)
    meaningful = [term for term in raw_terms if term not in EXCERPT_STOPWORDS]
    selected = meaningful or raw_terms
    return sorted(set(selected), key=lambda term: (-len(term), term))


def _find_term_position(compact: str, lowered: str, term: str) -> int:
    """Find a whole-word match first, falling back to substring search."""
    pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(term)}(?![A-Za-z0-9_])", re.IGNORECASE)
    if match := pattern.search(compact):
        return match.start()
    return lowered.find(term)


def _snap_window(compact: str, start: int, end: int) -> tuple[int, int]:
    """Avoid chopping words at excerpt edges when a nearby whitespace boundary exists."""
    if start > 0 and compact[start - 1] != " ":
        next_space = compact.find(" ", start, min(end, start + 24))
        if next_space != -1:
            start = next_space + 1
    if end < len(compact) and compact[end] != " ":
        prev_space = compact.rfind(" ", max(start, end - 24), end)
        if prev_space > start:
            end = prev_space
    return start, end


def make_excerpt(text: str, query: str, maximum: int = 500) -> str:
    """Create a compact query-aware excerpt without truncating chunk Markdown."""
    compact = " ".join(text.split())
    if len(compact) <= maximum:
        return compact
    lowered = compact.casefold()
    terms = _excerpt_terms(query)
    best_score = (-1, -1, 0)
    best_start = 0
    for term in terms:
        position = _find_term_position(compact, lowered, term)
        if position < 0:
            continue
        candidate_start = max(0, min(position - maximum // 3, len(compact) - maximum))
        window = lowered[candidate_start : candidate_start + maximum]
        coverage = sum(1 for candidate_term in terms if candidate_term in window)
        score = (coverage, len(term), -position)
        if score > best_score:
            best_score = score
            best_start = candidate_start
    start, end = _snap_window(compact, best_start, min(best_start + maximum, len(compact)))
    excerpt = compact[start:end].strip()
    return ("…" if start > 0 else "") + excerpt + ("…" if end < len(compact) else "")
