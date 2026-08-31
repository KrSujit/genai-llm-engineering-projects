"""
scraper.py — fetching and parsing web pages for the AI Brochure Generator.

This module knows nothing about LLMs. Its only job is:
  1. fetch a URL as HTML (with a short timeout, since we may be offline)
  2. turn that HTML into (a) clean visible text and (b) a list of candidate
     internal links a human would recognise as "about", "careers", etc.

Keeping this separate from generator.py means the "intelligence" (link
relevance + brochure writing) can be swapped or tested without touching the
networking/parsing code, and vice versa.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# A plain desktop User-Agent avoids a chunk of basic bot-blocking that would
# otherwise return a 403 for a request with Python's default UA string.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    )
}

REQUEST_TIMEOUT_SECONDS = 8

# Tags whose text is never shown to a visitor (scripts, styles, embedded
# SVG/media metadata) — stripped before we extract "visible" text.
NON_VISIBLE_TAGS = ["script", "style", "img", "input", "svg", "noscript", "head"]


@dataclass
class Link:
    """One hyperlink found on a page, with the anchor text a human would read."""

    url: str
    text: str = ""

    def __repr__(self) -> str:  # pragma: no cover - convenience only
        label = self.text.strip() or "(no text)"
        return f"Link({label!r} -> {self.url})"


@dataclass
class Page:
    """A fetched-and-parsed web page."""

    url: str
    title: str = ""
    text: str = ""
    links: list = field(default_factory=list)  # list[Link]


class FetchError(Exception):
    """Raised when a page cannot be retrieved (network, DNS, blocked, timeout, HTTP error)."""


def fetch_html(url: str, timeout: int = REQUEST_TIMEOUT_SECONDS) -> str:
    """Fetch raw HTML for a URL. Raises FetchError on any failure.

    This is deliberately a thin wrapper: all "what if the network is
    unavailable" handling lives at the pipeline level (see generator.py /
    the notebook), which decides whether to fall back to local fixtures.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=timeout)
        response.raise_for_status()
        return response.text
    except requests.RequestException as exc:
        raise FetchError(f"Could not fetch {url!r}: {exc}") from exc


BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li"]


def extract_visible_text(html: str, max_chars: int = 4000) -> str:
    """Strip scripts/styles/etc. and return the readable text of a page,
    one line per block-level element (heading/paragraph/list item).

    Real-world (and our fixture) HTML source often wraps a single
    paragraph's text across several indented source lines; naively
    splitting get_text() output on "\\n" would chop that one paragraph
    into several short "lines". Extracting per block tag instead and
    collapsing internal whitespace keeps each paragraph intact as one line,
    which the fallback brochure assembly (first-paragraph heuristics) and
    any LLM prompt both benefit from.
    """
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup.find_all(NON_VISIBLE_TAGS):
        tag.decompose()

    blocks = soup.find_all(BLOCK_TAGS)
    if not blocks:
        # Fallback for pages with no semantic block tags at all.
        blocks = [soup]

    lines = []
    for block in blocks:
        line = " ".join(block.get_text(separator=" ", strip=True).split())
        if line:
            lines.append(line)

    text = "\n".join(lines)
    return text[:max_chars]


def extract_links(html: str, base_url: str) -> list:
    """Return every <a href> on the page as an absolute-URL Link, deduped.

    Mailto/tel/javascript/anchor-only links are dropped since they are never
    useful brochure sources.
    """
    soup = BeautifulSoup(html, "html.parser")
    seen = set()
    links = []

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        absolute_url = urljoin(base_url, href)
        # Drop the fragment (#section) so we don't treat "/about#team" and
        # "/about" as two different pages.
        absolute_url = absolute_url.split("#")[0]
        if not absolute_url or absolute_url in seen:
            continue
        seen.add(absolute_url)

        text = anchor.get_text(strip=True)
        links.append(Link(url=absolute_url, text=text))

    return links


def same_domain(url: str, base_url: str) -> bool:
    """True if `url` is on the same registrable host as `base_url` (ignoring www.)."""

    def host(u: str) -> str:
        return urlparse(u).netloc.lower().removeprefix("www.")

    return host(url) == host(base_url)


def internal_links(links: list, base_url: str) -> list:
    """Filter a link list down to same-domain links only (drops social media,
    external partner sites, etc. before we even ask an LLM about relevance).
    """
    return [link for link in links if same_domain(link.url, base_url)]


def fetch_page(url: str, timeout: int = REQUEST_TIMEOUT_SECONDS) -> Page:
    """Fetch a URL and return a parsed Page (text + internal links)."""
    html = fetch_html(url, timeout=timeout)
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url

    return Page(
        url=url,
        title=title,
        text=extract_visible_text(html),
        links=internal_links(extract_links(html, url), url),
    )


def fetch_relevant_pages(links: list, limit: int = 5) -> dict:
    """Fetch a shortlist of Links (already filtered for relevance) and
    return {label: Page}, skipping (and logging) any that fail to fetch
    rather than aborting the whole pipeline over one broken link.
    """
    pages = {}
    for link in links[:limit]:
        label = link.text.strip() or link.url
        try:
            pages[label] = fetch_page(link.url)
        except FetchError as exc:
            print(f"  Skipping {link.url} ({exc})")
    return pages


def parse_local_page(html: str, url: str) -> Page:
    """Same as fetch_page, but for HTML we already have in hand (used for the
    offline fixture pages so the exact same parsing path is exercised whether
    the content came from the live web or from a local file)."""
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else url

    return Page(
        url=url,
        title=title,
        text=extract_visible_text(html),
        links=internal_links(extract_links(html, url), url),
    )
