"""crawl4ai scraper (SCRAPER=crawl4ai).

These tests never open a browser: _crawl() is replaced with a stub that
returns a fake crawl4ai result.
"""
import asyncio
from types import SimpleNamespace

import pytest

import gpt_researcher.scraper.crawl4ai_scraper.crawl4ai_scraper as c4
from gpt_researcher.scraper import Crawl4AIScraper
from gpt_researcher.scraper.scraper import Scraper


@pytest.fixture(autouse=True)
def reset_semaphore(monkeypatch):
    monkeypatch.setattr(c4, "_semaphore", None)
    yield
    c4._semaphore = None


def _result(**kw):
    defaults = dict(
        success=True,
        markdown=SimpleNamespace(
            raw_markdown="RAW " * 50, fit_markdown="FIT " * 50
        ),
        metadata={"title": "A page"},
        media={
            "images": [
                {"src": "https://example.com/low.png", "score": 1},
                {"src": "https://example.com/high.png", "score": 5},
                {"src": "data:image/png;base64,xx", "score": 9},
            ]
        },
        error_message="",
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


def _scraper_returning(monkeypatch, result):
    async def fake_crawl(self):
        return result

    monkeypatch.setattr(Crawl4AIScraper, "_crawl", fake_crawl)
    return Crawl4AIScraper("https://example.com/page")


def test_returns_fit_markdown_title_and_ranked_images(monkeypatch):
    s = _scraper_returning(monkeypatch, _result())
    content, images, title = asyncio.run(s.scrape_async())
    assert content.startswith("FIT")
    assert title == "A page"
    assert [i["url"] for i in images] == [
        "https://example.com/high.png",
        "https://example.com/low.png",
    ]


def test_falls_back_to_raw_markdown_when_fit_is_empty(monkeypatch):
    md = SimpleNamespace(raw_markdown="RAW " * 50, fit_markdown="  ")
    s = _scraper_returning(monkeypatch, _result(markdown=md))
    content, _, _ = asyncio.run(s.scrape_async())
    assert content.startswith("RAW")


def test_fit_markdown_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("CRAWL4AI_FIT_MARKDOWN", "false")
    s = _scraper_returning(monkeypatch, _result())
    content, _, _ = asyncio.run(s.scrape_async())
    assert content.startswith("RAW")


class _StrMarkdown(str):
    """Mimics crawl4ai's StringCompatibleMarkdown: a str with extra fields."""


def test_str_subclass_markdown_still_uses_fit(monkeypatch):
    md = _StrMarkdown("RAW " * 50)
    md.raw_markdown = "RAW " * 50
    md.fit_markdown = "FIT " * 50
    s = _scraper_returning(monkeypatch, _result(markdown=md))
    content, _, _ = asyncio.run(s.scrape_async())
    assert content.startswith("FIT")


def test_plain_string_markdown_from_older_crawl4ai(monkeypatch):
    s = _scraper_returning(monkeypatch, _result(markdown="old style " * 20))
    content, _, _ = asyncio.run(s.scrape_async())
    assert content.startswith("old style")


def test_failed_crawl_returns_empty_with_reason(monkeypatch):
    s = _scraper_returning(
        monkeypatch, _result(success=False, error_message="net::ERR_NAME_NOT_RESOLVED")
    )
    assert asyncio.run(s.scrape_async()) == ("", [], "")
    assert "ERR_NAME_NOT_RESOLVED" in s.failure_reason


def test_crawler_exception_returns_empty(monkeypatch):
    async def boom(self):
        raise RuntimeError("browser crashed")

    monkeypatch.setattr(Crawl4AIScraper, "_crawl", boom)
    s = Crawl4AIScraper("https://example.com/page")
    assert asyncio.run(s.scrape_async()) == ("", [], "")
    assert "browser crashed" in s.failure_reason


def test_non_dict_metadata_gives_empty_title(monkeypatch):
    s = _scraper_returning(monkeypatch, _result(metadata=None))
    _, _, title = asyncio.run(s.scrape_async())
    assert title == ""


def test_concurrency_is_capped(monkeypatch):
    monkeypatch.setenv("CRAWL4AI_CONCURRENCY", "2")
    state = {"active": 0, "peak": 0}

    async def slow_crawl(self):
        state["active"] += 1
        state["peak"] = max(state["peak"], state["active"])
        await asyncio.sleep(0.02)
        state["active"] -= 1
        return _result()

    monkeypatch.setattr(Crawl4AIScraper, "_crawl", slow_crawl)

    async def run():
        scrapers = [Crawl4AIScraper(f"https://example.com/{i}") for i in range(6)]
        return await asyncio.gather(*(s.scrape_async() for s in scrapers))

    results = asyncio.run(run())
    assert len(results) == 6
    assert state["peak"] == 2


@pytest.mark.parametrize("value", ["0", "-1", "abc"])
def test_bad_concurrency_value_uses_default(monkeypatch, value):
    monkeypatch.setenv("CRAWL4AI_CONCURRENCY", value)
    assert c4._get_semaphore()._value == 3


def test_scraper_routes_crawl4ai_key(monkeypatch):
    scraper = Scraper.__new__(Scraper)
    scraper.scraper = "crawl4ai"
    assert scraper.get_scraper("https://example.com/page") is Crawl4AIScraper
    # PDFs and arXiv keep their dedicated scrapers.
    assert scraper.get_scraper("https://example.com/a.pdf") is not Crawl4AIScraper
