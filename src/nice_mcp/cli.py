"""Command-line interface for corpus and server operations."""

import json
import time
from pathlib import Path
from typing import Any

import typer

from nice_mcp.config import DEFAULT_DENSE_MODEL_ID, RetrieverMode, Settings, configure_logging, get_settings
from nice_mcp.corpus.artifact import install_artifact, package_snapshot
from nice_mcp.corpus.build import BUILD_COMPONENTS, build_corpus_snapshot, reindex_snapshot
from nice_mcp.corpus.models import DocChunk
from nice_mcp.corpus.snapshot import (
    SnapshotManifest,
    activate_snapshot,
    load_snapshot,
    prune_snapshots,
    verify_component,
)
from nice_mcp.corpus.validation import validate_chunks
from nice_mcp.retrieval import RankedChunk, Retriever, create_retriever
from nice_mcp.retrieval.bm25 import BM25Retriever
from nice_mcp.retrieval.hybrid import HybridRetriever
from nice_mcp.server.app import create_http_app, create_mcp_server
from nice_mcp.server.runtime import CorpusService, make_excerpt

app = typer.Typer(no_args_is_help=True, help="Build and serve NiceGUI documentation snapshots.")


@app.callback()
def _configure_cli() -> None:
    """Configure stderr logging for all CLI subcommands."""
    configure_logging(get_settings().log_level)


def _parse_component_set(value: str, *, allowed: set[str], require: str | None = None) -> set[str]:
    """Parse and validate a comma-separated component list."""
    items = {item.strip() for item in value.split(",") if item.strip()}
    if require:
        items.add(require)
    if invalid := items - allowed:
        raise typer.BadParameter(f"unknown components: {sorted(invalid)}")
    return items


@app.command("build-corpus")
def build_corpus(
    output_root: Path = typer.Option(Path("data"), help="Snapshot root containing snapshots/ and current."),
    retrievers: str = typer.Option("bm25", help="Comma-separated components: bm25,dense."),
    regression_override: str | None = typer.Option(None, help="Audited reason to bypass count regression gates."),
    full_rebuild: bool = typer.Option(False, "--full-rebuild", help="Ignore reusable page chunks."),
    dense_device: str = typer.Option("auto", help="Dense build device: auto, cpu, cuda, or mps."),
    dense_model: str = typer.Option(
        DEFAULT_DENSE_MODEL_ID, help="Hugging Face model ID for tokenization and dense embeddings."
    ),
) -> None:
    """Fetch, chunk, index, validate, and atomically activate a corpus."""
    requested = _parse_component_set(retrievers, allowed=BUILD_COMPONENTS, require="bm25")
    current = output_root / "current"
    built = build_corpus_snapshot(
        output_root,
        requested,
        regression_override=regression_override,
        full_rebuild=full_rebuild,
        dense_device=dense_device,
        dense_model=dense_model,
    )
    activate_snapshot(built.path, current)
    typer.echo(built.manifest.model_dump_json(indent=2))


@app.command("build-index")
def build_index(
    snapshot: Path = typer.Argument(..., exists=True),
    output_root: Path = typer.Option(Path("data")),
    retrievers: str = typer.Option("bm25,dense"),
    dense_device: str = typer.Option("auto", help="Dense build device: auto, cpu, cuda, or mps."),
    dense_model: str | None = typer.Option(None, help="Override dense model ID (defaults to snapshot tokenizer)."),
) -> None:
    """Create a new immutable revision with selected retrieval components."""
    requested = _parse_component_set(retrievers, allowed=BUILD_COMPONENTS, require="bm25")
    built = reindex_snapshot(snapshot, output_root, requested, dense_device=dense_device, dense_model=dense_model)
    typer.echo(str(built.path))


@app.command("validate-corpus")
def validate_corpus(snapshot: Path = typer.Argument(..., exists=True)) -> None:
    """Validate a built immutable corpus snapshot."""
    manifest, chunks = load_snapshot(snapshot)
    report = validate_chunks(chunks)
    typer.echo(json.dumps({**report.__dict__, "corpus_revision": manifest.corpus_revision}, indent=2))


@app.command("package-corpus")
def package_corpus(snapshot: Path, output: Path | None = None) -> None:
    """Package a validated snapshot as a separately deployable artifact."""
    manifest, _ = load_snapshot(snapshot)
    target = output or Path("artifacts") / f"nicegui-corpus-{manifest.corpus_revision.removeprefix('sha256:')}.tar.gz"
    typer.echo(str(package_snapshot(snapshot, target)))


@app.command("install-corpus")
def install_corpus(
    archive: Path = typer.Argument(..., exists=True), output_root: Path = typer.Option(Path("data"))
) -> None:
    """Install, validate, and atomically select a corpus artifact."""
    target = install_artifact(archive, output_root / "snapshots")
    activate_snapshot(target, output_root / "current")
    typer.echo(str(target))


@app.command("prune-snapshots")
def prune_snapshots_command(
    output_root: Path = typer.Option(Path("data"), help="Snapshot root containing snapshots/ and current."),
    keep: int = typer.Option(2, min=1, help="Number of snapshots to retain (always includes active current)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show snapshots that would be removed without deleting."),
) -> None:
    """Delete old immutable snapshots to reclaim disk space."""
    removed = prune_snapshots(output_root, keep=keep, dry_run=dry_run)
    action = "Would remove" if dry_run else "Removed"
    if not removed:
        typer.echo("No snapshots to prune.")
        return
    for path in removed:
        typer.echo(f"{action}: {path}")


def _build_compare_retrievers(
    resolved: Path,
    manifest: SnapshotManifest,
    *,
    dense_device: str,
    verify: bool,
) -> dict[str, Retriever]:
    """Instantiate all retrievers supported by a snapshot without loading dense weights twice."""
    bm25_component = manifest.components.get("bm25")
    if bm25_component is None:
        raise RuntimeError("snapshot does not contain required 'bm25' component")
    bm25 = BM25Retriever.load(verify_component(resolved, "bm25", bm25_component, verify_checksum=verify))
    retrievers: dict[str, Retriever] = {RetrieverMode.BM25.value: bm25}
    dense_component = manifest.components.get("dense")
    if dense_component is not None:
        from nice_mcp.retrieval.dense import DenseRetriever

        dense_path = verify_component(resolved, "dense", dense_component, verify_checksum=verify)
        dense = DenseRetriever.load(dense_path, device=dense_device)
        retrievers[RetrieverMode.DENSE.value] = dense
        retrievers[RetrieverMode.HYBRID.value] = HybridRetriever(bm25, dense)
    return retrievers


def _format_mode_results(
    query: str,
    ranked: list[RankedChunk],
    chunks_by_id: dict[str, DocChunk],
    *,
    show_scores: bool,
) -> list[dict[str, Any]]:
    """Convert ranked chunk IDs into displayable search records."""
    records: list[dict[str, Any]] = []
    for item in ranked:
        chunk = chunks_by_id[item.chunk_id]
        record: dict[str, Any] = {
            "chunk_id": chunk.chunk_id,
            "page_id": chunk.page_id,
            "title": chunk.title,
            "heading_path": list(chunk.heading_path),
            "canonical_url": chunk.canonical_url,
            "excerpt": make_excerpt(chunk.content_markdown, query),
        }
        if show_scores:
            record["score"] = round(item.score, 6)
        records.append(record)
    return records


def _echo_mode_results(
    mode_name: str,
    elapsed_ms: float,
    records: list[dict[str, Any]],
    *,
    show_scores: bool,
) -> None:
    """Render one retriever's search results cleanly for terminal inspection."""
    typer.echo(f"\n=== {mode_name} ({elapsed_ms:.1f}ms, {len(records)} results) ===")
    if not records:
        typer.echo("  (no results)")
        return
    for rank, record in enumerate(records, start=1):
        headings = " > ".join(record["heading_path"])
        score_suffix = f" (score={record['score']:.4f})" if show_scores else ""
        typer.echo(f"{rank}. [{record['chunk_id']}] {headings}{score_suffix}")
        typer.echo(f"   {record['canonical_url']}")
        typer.echo(f"   {record['excerpt']}")


@app.command("search")
def search(
    query: str = typer.Argument(..., help="Documentation query to run against a built snapshot."),
    snapshot: Path | None = typer.Option(None, help="Snapshot directory (defaults to NICE_MCP_SNAPSHOT_PATH)."),
    retriever: RetrieverMode | None = typer.Option(None, help="Retriever mode: bm25, dense, or hybrid."),
    limit: int = typer.Option(5, min=1, max=50, help="Maximum number of ranked chunks to return."),
    dense_device: str | None = typer.Option(None, help="Dense device override: auto, cpu, cuda, or mps."),
    compare: bool = typer.Option(False, "--compare", help="Compare all retrievers present in the snapshot."),
    show_scores: bool = typer.Option(False, "--show-scores", help="Display raw internal retriever scores."),
    as_json: bool = typer.Option(False, "--json", help="Output results as JSON."),
    verify: bool = typer.Option(False, "--verify/--no-verify", help="Verify component checksums before searching."),
) -> None:
    """Query a local corpus snapshot directly from the command line."""
    if not query.strip():
        raise typer.BadParameter("query must not be blank")
    settings = get_settings()
    target_snapshot = (snapshot or settings.snapshot_path).resolve(strict=True)
    effective_device = dense_device or settings.dense_device
    effective_mode = retriever or settings.retriever

    manifest, chunks = load_snapshot(target_snapshot, verify_components=False)
    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

    if compare:
        retrievers = _build_compare_retrievers(target_snapshot, manifest, dense_device=effective_device, verify=verify)
    else:
        retrievers = {
            effective_mode.value: create_retriever(
                effective_mode,
                target_snapshot,
                manifest,
                dense_device=effective_device,
                verify_components=verify,
            )
        }

    mode_outputs: dict[str, dict[str, Any]] = {}
    for mode_name, impl in retrievers.items():
        started = time.perf_counter()
        ranked = impl.search(query, limit)
        elapsed_ms = (time.perf_counter() - started) * 1000
        records = _format_mode_results(query, ranked, chunks_by_id, show_scores=show_scores)
        mode_outputs[mode_name] = {"elapsed_ms": round(elapsed_ms, 2), "results": records}

    if as_json:
        payload: dict[str, Any] = {
            "query": query,
            "corpus_revision": manifest.corpus_revision,
        }
        if compare:
            payload["modes"] = mode_outputs
        else:
            only_mode = effective_mode.value
            payload["retriever"] = only_mode
            payload["elapsed_ms"] = mode_outputs[only_mode]["elapsed_ms"]
            payload["results"] = mode_outputs[only_mode]["results"]
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    typer.echo(f"Snapshot: {manifest.corpus_revision} ({len(chunks)} chunks)")
    for mode_name, data in mode_outputs.items():
        _echo_mode_results(mode_name, data["elapsed_ms"], data["results"], show_scores=show_scores)


def _load_service() -> tuple[Settings, CorpusService]:
    """Load runtime settings and corpus service."""
    settings = get_settings()
    return settings, CorpusService.load(
        settings.snapshot_path,
        settings.retriever,
        dense_device=settings.dense_device,
        verify_components=settings.verify_on_startup,
    )


@app.command("serve")
def serve() -> None:
    """Serve Streamable HTTP at /mcp."""
    import uvicorn

    settings, service = _load_service()
    uvicorn.run(
        create_http_app(service),
        host=settings.host,
        port=settings.port,
    )


@app.command("stdio")
def stdio() -> None:
    """Run a local stdio MCP transport for testing."""
    _, service = _load_service()
    create_mcp_server(service).run("stdio")


def main() -> None:
    """Run the Typer application."""
    app()
