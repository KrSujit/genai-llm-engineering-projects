"""
generator.py — the "intelligence" layer of the AI Brochure Generator.

Two jobs, each with an LLM path and a no-API-key fallback path:

  1. select_relevant_links()  — decide which internal links are worth
     following (About, Careers, Products...) versus noise (Privacy Policy,
     Login, Terms).
  2. write_brochure()         — turn the scraped page text into a short
     marketing brochure in Markdown.

Both functions look at os.environ["OPENAI_API_KEY"]. If it's missing, or if
the OpenAI call raises for any reason (network, quota, bad response), we
catch it and drop to a deterministic fallback rather than letting the whole
pipeline fail — this project is meant to run in sandboxes with no LLM access
at all. Every code path prints which strategy it used so it's obvious in
notebook output which one ran.
"""

from __future__ import annotations

import json
import os
import re

from scraper import Link, Page

MODEL = "gpt-4o-mini"

# ---------------------------------------------------------------------------
# Keyword fallback vocabulary (used when no OPENAI_API_KEY is set, or the
# OpenAI call fails). Anchor text OR the URL path is checked against these.
# ---------------------------------------------------------------------------
RELEVANT_KEYWORDS = [
    "about", "company", "product", "service", "career", "careers",
    "team", "mission", "who we are", "solutions",
]
IRRELEVANT_KEYWORDS = [
    "privacy", "terms", "login", "log in", "sign in", "signup", "sign up",
    "cookie", "legal", "security-disclosure",
]


def get_openai_client():
    """Return an OpenAI client if OPENAI_API_KEY is set, else None.

    Import is done lazily/defensively so the whole module still works in an
    environment where the `openai` package is present but unusable, or the
    key is simply absent (the overwhelmingly likely case in a sandbox).
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return None
    try:
        from openai import OpenAI

        return OpenAI(api_key=api_key)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Step 1: link relevance
# ---------------------------------------------------------------------------

def _keyword_is_relevant(link: Link) -> bool:
    haystack = f"{link.text} {link.url}".lower()
    if any(bad in haystack for bad in IRRELEVANT_KEYWORDS):
        return False
    return any(good in haystack for good in RELEVANT_KEYWORDS)


def select_links_keyword_fallback(links: list) -> list:
    """FALLBACK PATH (no LLM): keep a link if its anchor text or URL contains
    one of RELEVANT_KEYWORDS and none of IRRELEVANT_KEYWORDS. Simple, fast,
    and good enough for a well-structured nav menu — it just can't use
    judgment on ambiguous link text the way an LLM can.
    """
    return [link for link in links if _keyword_is_relevant(link)]


def select_links_llm(client, company_name: str, links: list) -> list:
    """LLM PATH: ask the model to pick brochure-worthy links from the full
    list and return them as JSON. Raises on any failure so the caller can
    fall back — this function does not swallow errors itself.
    """
    link_list_text = "\n".join(f"- {link.text!r} -> {link.url}" for link in links)

    system_prompt = (
        "You decide which links on a company website are worth including "
        "when researching the company for a short marketing brochure. "
        "Good links: About/Company, Products/Services, Careers/Jobs/Team, "
        "Mission/Values. Bad links: Privacy Policy, Terms of Service, "
        "Login/Sign in, cookie settings, or anything not about the company "
        "itself. Respond with ONLY a JSON object of the form "
        '{"links": [{"url": "...", "reason": "about"}, ...]} '
        "using the exact URLs given to you, and nothing else."
    )
    user_prompt = f"Company: {company_name}\n\nLinks found on the site:\n{link_list_text}"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    payload = json.loads(response.choices[0].message.content)
    chosen_urls = {item["url"] for item in payload.get("links", [])}
    return [link for link in links if link.url in chosen_urls]


def select_relevant_links(links: list, company_name: str = "the company") -> tuple:
    """Orchestrator for step 1. Tries the LLM if a client is available,
    falls back to keyword matching on any failure. Returns
    (relevant_links, method_used) where method_used is "llm" or "keyword-fallback".
    """
    client = get_openai_client()
    if client is not None:
        try:
            relevant = select_links_llm(client, company_name, links)
            if relevant:
                return relevant, "llm"
            print("LLM returned zero relevant links — falling back to keyword filter.")
        except Exception as exc:
            print(f"OpenAI link classification failed ({exc}); falling back to keyword filter.")

    return select_links_keyword_fallback(links), "keyword-fallback"


# ---------------------------------------------------------------------------
# Step 2: brochure writing
# ---------------------------------------------------------------------------

def _pages_to_context(pages: dict) -> str:
    """Flatten {label: Page} into a plain-text block for an LLM prompt."""
    chunks = []
    for label, page in pages.items():
        chunks.append(f"=== {label} ({page.url}) ===\n{page.text[:2500]}")
    return "\n\n".join(chunks)


def write_brochure_llm(client, company_name: str, pages: dict) -> str:
    """LLM PATH: ask the model to write the brochure from the scraped page
    text. Raises on failure so the caller can fall back.
    """
    context = _pages_to_context(pages)
    system_prompt = (
        "You are a marketing copywriter. Using ONLY the page content "
        "provided, write a short marketing brochure for the company in "
        "Markdown. Include these sections, in this order: "
        "'## Company Overview', '## What They Do', '## Culture & Careers', "
        "and '## Get In Touch' (a short call to action). "
        "Keep it concise, factual, and upbeat — do not invent facts that "
        "are not supported by the provided content."
    )
    user_prompt = f"Company name: {company_name}\n\nScraped page content:\n{context}"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.5,
    )
    return response.choices[0].message.content.strip()


def _first_paragraph(text: str, min_len: int = 40) -> str:
    """Pull the first reasonably long line out of extracted page text — a
    crude stand-in for "first paragraph" once HTML has been flattened to
    plain text."""
    for line in text.splitlines():
        line = line.strip()
        if len(line) >= min_len:
            return line
    return text.strip()[:280]


def _headings_and_bullets(text: str, max_items: int = 4) -> list:
    """Very rough heuristic: lines that look like short heading-ish
    fragments (title case, no trailing period, under ~60 chars) or bullet
    points, used to fill the fallback brochure with real scraped detail
    instead of only the first paragraph."""
    candidates = []
    for line in text.splitlines():
        line = line.strip("-• \t")
        if not line:
            continue
        looks_like_heading = len(line) < 60 and not line.endswith(".")
        if looks_like_heading and line not in candidates:
            candidates.append(line)
        if len(candidates) >= max_items:
            break
    return candidates


def write_brochure_template_fallback(company_name: str, pages: dict) -> str:
    """FALLBACK PATH (no LLM): assemble a brochure straight from the scraped
    text — first paragraph of the About/home page for the overview, a few
    heading-like lines from the Products page for "what they do", and the
    same for Careers. No text is invented; everything traces back to a
    scraped page.
    """
    def find(*keywords):
        for label, page in pages.items():
            if any(keyword in label.lower() for keyword in keywords):
                return page
        return None

    home_page = find("home") or next(iter(pages.values()))
    about_page = find("about") or home_page
    products_page = find("product", "service") or home_page
    careers_page = find("career", "team") or home_page

    overview = _first_paragraph(about_page.text)
    what_they_do_bullets = _headings_and_bullets(products_page.text)
    culture_paragraph = _first_paragraph(careers_page.text)

    lines = [f"# {company_name}", ""]
    lines += ["## Company Overview", "", overview, ""]

    lines += ["## What They Do", ""]
    if what_they_do_bullets:
        for item in what_they_do_bullets:
            lines.append(f"- {item}")
    else:
        lines.append(_first_paragraph(products_page.text))
    lines.append("")

    lines += ["## Culture & Careers", "", culture_paragraph, ""]

    lines += [
        "## Get In Touch",
        "",
        f"Interested in {company_name}? Visit {home_page.url} to learn more "
        "and get in touch.",
    ]

    return "\n".join(lines)


def write_brochure(company_name: str, pages: dict) -> tuple:
    """Orchestrator for step 2. Returns (markdown, method_used)."""
    client = get_openai_client()
    if client is not None:
        try:
            markdown = write_brochure_llm(client, company_name, pages)
            return markdown, "llm"
        except Exception as exc:
            print(f"OpenAI brochure generation failed ({exc}); falling back to template assembly.")

    return write_brochure_template_fallback(company_name, pages), "template-fallback"
