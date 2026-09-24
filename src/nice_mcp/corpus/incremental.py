"""Incremental reconstruction of immutable documentation corpora."""

import re

from pydantic import BaseModel, ConfigDict

from nice_mcp.config import BuildConfig
from nice_mcp.corpus.chunking import TokenCounter, chunk_page
from nice_mcp.corpus.models import DocChunk, RawPage
from nice_mcp.corpus.snapshot import SnapshotManifest

SECTION_PAGE_LINK = re.compile(r"^\[[^]]+\]\(/documentation/([^#/)]+)\)$")


class IncrementalBuildStats(BaseModel):
    """Non-canonical observability for one corpus reconstruction."""

    model_config = ConfigDict(frozen=True)

    added_pages: int
    changed_pages: int
    removed_pages: int
    reused_pages: int
    rebuilt_chunks: int
    reused_chunks: int


def chunk_incrementally(
    pages: list[RawPage],
    *,
    build_config: BuildConfig,
    previous_manifest: SnapshotManifest | None = None,
    previous_chunks: list[DocChunk] | None = None,
    force_full: bool = False,
    token_counter: TokenCounter,
) -> tuple[list[DocChunk], IncrementalBuildStats]:
    """Reuse unchanged page chunks when every chunk-producing input is compatible."""
    prior_chunks_by_page: dict[str, list[DocChunk]] = {}
    for chunk in previous_chunks or []:
        prior_chunks_by_page.setdefault(chunk.page_id, []).append(chunk)

    compatible = not force_full and previous_manifest is not None and previous_manifest.build_config == build_config
    prior_hashes = previous_manifest.source_hashes if compatible else {}
    current_ids = {page.page_id for page in pages}
    prior_ids = set(previous_manifest.source_hashes) if previous_manifest else set()

    chunks: list[DocChunk] = []
    reused_page_ids: set[str] = set()
    added_pages = 0
    changed_pages = 0
    reused_pages = 0
    for page in sorted(pages, key=lambda item: item.page_id):
        unchanged = prior_hashes.get(page.page_id) == page.source_hash
        has_prior_chunks = page.page_id in prior_chunks_by_page
        if unchanged and has_prior_chunks:
            reused = _order_page_chunks(prior_chunks_by_page[page.page_id])
            chunks.extend(reused)
            reused_page_ids.add(page.page_id)
            reused_pages += 1
            continue
        rebuilt = chunk_page(
            page,
            preferred_tokens=build_config.preferred_tokens,
            hard_tokens=build_config.hard_tokens,
            token_counter=token_counter,
        )
        chunks.extend(rebuilt)
        if page.page_id in prior_ids:
            changed_pages += 1
        else:
            added_pages += 1

    retained = _remove_section_aggregates(chunks)
    reused_chunks = sum(1 for chunk in retained if chunk.page_id in reused_page_ids)
    rebuilt_chunks = len(retained) - reused_chunks
    return retained, IncrementalBuildStats(
        added_pages=added_pages,
        changed_pages=changed_pages,
        removed_pages=len(prior_ids - current_ids),
        reused_pages=reused_pages,
        rebuilt_chunks=rebuilt_chunks,
        reused_chunks=reused_chunks,
    )


def _fallback_sort_key(item: DocChunk) -> tuple[tuple[str, ...], int, str]:
    """Deterministic fallback ordering when chunk links are absent or cyclic."""
    return (item.heading_path, item.local_ordinal, item.chunk_id)


def _order_page_chunks(page_chunks: list[DocChunk]) -> list[DocChunk]:
    """Reconstruct document reading order from chunk adjacency links."""
    by_id = {chunk.chunk_id: chunk for chunk in page_chunks}
    heads = sorted(
        (chunk for chunk in page_chunks if chunk.previous_chunk_id not in by_id),
        key=_fallback_sort_key,
    )
    ordered: list[DocChunk] = []
    visited: set[str] = set()
    for head in heads:
        current: DocChunk | None = head
        while current is not None and current.chunk_id not in visited:
            ordered.append(current)
            visited.add(current.chunk_id)
            current = by_id.get(current.next_chunk_id) if current.next_chunk_id else None
    if len(ordered) < len(page_chunks):
        remaining = sorted((chunk for chunk in page_chunks if chunk.chunk_id not in visited), key=_fallback_sort_key)
        ordered.extend(remaining)
    return ordered


def _remove_section_aggregates(chunks: list[DocChunk]) -> list[DocChunk]:
    """Drop section-page copies when the corresponding documentation page exists."""
    canonical_pages = {chunk.page_id for chunk in chunks if not chunk.page_id.startswith("section_")}
    retained = [chunk for chunk in chunks if not _is_section_aggregate(chunk, canonical_pages)]
    by_page: dict[str, list[DocChunk]] = {}
    for chunk in retained:
        by_page.setdefault(chunk.page_id, []).append(chunk)
    return [
        chunk.model_copy(
            update={
                "previous_chunk_id": page_chunks[index - 1].chunk_id if index else None,
                "next_chunk_id": page_chunks[index + 1].chunk_id if index + 1 < len(page_chunks) else None,
            }
        )
        for page_chunks in by_page.values()
        for index, chunk in enumerate(page_chunks)
    ]


def _is_section_aggregate(chunk: DocChunk, canonical_pages: set[str]) -> bool:
    """Identify a section-page subtree that mirrors a canonical documentation page."""
    if not chunk.page_id.startswith("section_"):
        return False
    for heading in chunk.heading_path:
        match = SECTION_PAGE_LINK.fullmatch(heading)
        if match is not None and match.group(1) in canonical_pages:
            return True
    return False
