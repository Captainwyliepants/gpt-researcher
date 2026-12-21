"""Scraper backed by crawl4ai (https://github.com/unclecode/crawl4ai).

crawl4ai drives a local headless browser, so it reads JavaScript-heavy pages
that plain HTTP scrapers miss, and it needs no API key. Its "fit markdown"
output drops navigation, footers and other boilerplate before the text reaches
the LLM.

Enable it with ``SCRAPER=crawl4ai``. It needs the optional ``crawl4ai``
package and a Playwright browser (``pip install crawl4ai`` then
``crawl4ai-setup``).

Environment variables:
    CRAWL4AI_CONCURRENCY      Max pages fetched at once (default 3). Each fetch
                              opens a browser, so keep this small.
    CRAWL4AI_PAGE_TIMEOUT_MS  Per-page timeout in milliseconds (default 30000).
    CRAWL4AI_FIT_MARKDOWN     "false" returns the full page markdown instead of
                              the pruned "fit" markdown (default true).
"""
import asyncio
import os

_semaphore: asyncio.Semaphore | None = None


def _get_semaphore() -> asyncio.Semaphore:
    global _semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(_int_env("CRAWL4AI_CONCURRENCY", 3))
    return _semaphore


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def _use_fit_markdown() -> bool:
    return os.environ.get("CRAWL4AI_FIT_MARKDOWN", "true").strip().lower() not in (
        "0",
        "false",
        "no",
    )


def _pick_markdown(markdown, use_fit: bool) -> str:
    """Return fit markdown when available and wanted, else the raw markdown.

    Current crawl4ai returns a ``str`` subclass that also carries
    ``raw_markdown`` and ``fit_markdown``; some older releases return a plain
    string. Check for the attributes first, since the subclass passes an
    ``isinstance(str)`` test too.
    """
    if markdown is None:
        return ""
    if not hasattr(markdown, "raw_markdown") and not hasattr(markdown, "fit_markdown"):
        return str(markdown)
    fit = getattr(markdown, "fit_markdown", None) or ""
    raw = getattr(markdown, "raw_markdown", None) or str(markdown)
    if use_fit and fit.strip():
        return fit
    return raw


def _image_urls(media, limit: int = 10) -> list[dict]:
    """Map crawl4ai's media images to gpt-researcher's image dicts.

    crawl4ai scores each image; keep the highest-scoring ones, like
    ``get_relevant_images`` does for the other scrapers.
    """
    images = (media or {}).get("images") or []
    picked = []
    for img in images:
        src = img.get("src") if isinstance(img, dict) else None
        if not src or not src.startswith(("http://", "https://")):
            continue
        score = img.get("score") or 0
        picked.append({"url": src, "score": score})
    picked.sort(key=lambda i: i["score"], reverse=True)
    return picked[:limit]


class Crawl4AIScraper:
    """Fetch a page with crawl4ai and return (content, image_urls, title)."""

    def __init__(self, link, session=None):
        self.link = link
        self.session = session
        self.failure_reason = None

    async def _crawl(self):
        try:
            from crawl4ai import (
                AsyncWebCrawler,
                BrowserConfig,
                CacheMode,
                CrawlerRunConfig,
                DefaultMarkdownGenerator,
                PruningContentFilter,
            )
        except ImportError as e:
            raise ImportError(
                "SCRAPER=crawl4ai needs the crawl4ai package. "
                "Install it with `pip install crawl4ai` and run `crawl4ai-setup`."
            ) from e

        browser_config = BrowserConfig(headless=True, verbose=False)
        run_config = CrawlerRunConfig(
            cache_mode=CacheMode.BYPASS,
            page_timeout=_int_env("CRAWL4AI_PAGE_TIMEOUT_MS", 30000),
            markdown_generator=DefaultMarkdownGenerator(
                content_filter=PruningContentFilter()
            ),
            verbose=False,
        )
        async with AsyncWebCrawler(config=browser_config) as crawler:
            return await crawler.arun(url=self.link, config=run_config)

    async def scrape_async(self) -> tuple:
        async with _get_semaphore():
            try:
                result = await self._crawl()
            except ImportError:
                raise
            except Exception as e:
                self.failure_reason = f"crawl4ai error: {e}"
                print(f"Error! : {e}")
                return "", [], ""

        if not getattr(result, "success", False):
            self.failure_reason = (
                f"crawl4ai failed: {getattr(result, 'error_message', '') or 'unknown error'}"
            )
            return "", [], ""

        content = _pick_markdown(getattr(result, "markdown", None), _use_fit_markdown())
        metadata = getattr(result, "metadata", None)
        title = (metadata.get("title") or "") if isinstance(metadata, dict) else ""
        images = _image_urls(getattr(result, "media", None))
        return content, images, title

    def scrape(self) -> tuple:
        """Sync entry point for callers outside an event loop."""
        return asyncio.run(self.scrape_async())
