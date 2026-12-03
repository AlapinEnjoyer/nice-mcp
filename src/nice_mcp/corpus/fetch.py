"""Offline Markdown ingestion."""

import asyncio
import logging

import httpx
from pydantic import TypeAdapter

from nice_mcp import __version__
from nice_mcp.corpus.discovery import SearchIndexEntry, discover_page_urls, page_id_from_url
from nice_mcp.corpus.models import RawPage

logger = logging.getLogger(__name__)

USER_AGENT = f"nice-mcp-indexer/{__version__} (+https://github.com/AlapinEnjoyer/nice-mcp)"
SEARCH_INDEX_ADAPTER = TypeAdapter(list[SearchIndexEntry])
RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_RETRY_BASE_DELAY = 0.5


class IngestionError(RuntimeError):
    """Raise when ingestion of the markdown could not be completed"""


def _retry_delay(attempt: int, response: httpx.Response | None, base_delay: float) -> float:
    """Compute bounded backoff delay, honoring numeric Retry-After headers when present."""
    if response is not None and (retry_after := response.headers.get("retry-after")):
        try:
            return min(max(float(retry_after), 0.0), 30.0)
        except ValueError:
            pass
    return min(base_delay * (2 ** (attempt - 1)), 10.0)


async def _get_with_retry(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
    base_delay: float = DEFAULT_RETRY_BASE_DELAY,
) -> httpx.Response:
    """Perform an HTTP GET with exponential backoff on transient failures."""
    for attempt in range(1, max_attempts + 1):
        try:
            response = await client.get(url, headers=headers)
        except (httpx.TimeoutException, httpx.TransportError) as error:
            if attempt == max_attempts:
                raise
            delay = _retry_delay(attempt, None, base_delay)
            logger.warning("Transient fetch error for %s (%s); retrying in %.1fs", url, error, delay)
            await asyncio.sleep(delay)
            continue

        if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_attempts:
            delay = _retry_delay(attempt, response, base_delay)
            logger.warning("HTTP %d for %s; retrying in %.1fs", response.status_code, url, delay)
            await asyncio.sleep(delay)
            continue

        response.raise_for_status()
        return response
    raise AssertionError("unreachable")


def _validate_markdown(response: httpx.Response) -> str:
    content_type = response.headers.get("content-type", "").lower()
    body = response.text.replace("\r\n", "\n")
    if "html" in content_type or "<html" in body[:500].lower():
        raise IngestionError(f"expected Markdown, received HTML from {response.url}")
    if len(body.strip()) < 100:
        raise IngestionError(f"unusually small Markdown body from {response.url}")
    return body


async def fetch_corpus(
    index_url: str,
    *,
    concurrency: int = 10,
    max_attempts: int = DEFAULT_MAX_ATTEMPTS,
) -> list[RawPage]:
    """Discover and fetch the full canonical NiceGUI Markdown corpus."""
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    timeout = httpx.Timeout(20.0, connect=10.0)
    headers = {"User-Agent": USER_AGENT}
    async with httpx.AsyncClient(timeout=timeout, limits=limits, headers=headers, follow_redirects=True) as client:
        # Load the NiceGUI search index and validate its JSON against our expected schema.
        try:
            index_response = await _get_with_retry(client, index_url, max_attempts=max_attempts)
            entries = SEARCH_INDEX_ADAPTER.validate_python(index_response.json())
        except (httpx.HTTPError, ValueError) as error:
            raise IngestionError("NiceGUI search index fetch failed") from error
        urls = discover_page_urls(entries)
        if not urls:
            raise IngestionError("NiceGUI search index yielded no documentation pages")
        logger.info("Discovered %d documentation pages from %s", len(urls), index_url)
        semaphore = asyncio.Semaphore(concurrency)

        async def fetch_one(url: str) -> RawPage:
            page_id = page_id_from_url(url)
            request_headers = {"Accept": "text/markdown", "User-Agent": USER_AGENT}
            async with semaphore:
                response = await _get_with_retry(client, url, headers=request_headers, max_attempts=max_attempts)
            content = _validate_markdown(response)
            return RawPage.from_markdown(
                page_id=page_id,
                canonical_url=url,
                content_markdown=content,
            )

        try:
            return list(await asyncio.gather(*(fetch_one(url) for url in urls)))
        except (httpx.HTTPError, ValueError) as error:
            raise IngestionError("NiceGUI corpus ingestion failed") from error
