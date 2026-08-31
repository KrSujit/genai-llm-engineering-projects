# AI-Powered Brochure Generator

Scrapes a company website, decides which of its internal links are actually
worth reading for a marketing brochure (About, Products, Careers — not
Privacy Policy or Login), pulls the text from those pages, and writes a
short brochure from it.

Every step has an LLM path and a deterministic fallback path, and the
pipeline is designed to run cleanly even with **no `OPENAI_API_KEY`** and
**no outbound network access** — which is exactly how it was executed and
committed in this repo (see [Example Walkthrough](#example-walkthrough)).

## Overview

Given a company's homepage URL, the pipeline:

1. Fetches the homepage and extracts its visible text and every internal
   (same-domain) link.
2. Classifies which of those links are brochure-relevant — About, Products,
   Careers, Team, Mission — versus noise like Privacy Policy, Terms, or
   Login. This uses an LLM classifier when `OPENAI_API_KEY` is set, and a
   keyword filter otherwise.
3. Fetches the content of the pages that survived step 2.
4. Generates a short Markdown brochure covering **Company Overview**,
   **What They Do**, **Culture & Careers**, and a closing **call to
   action** — again via an LLM when available, or a templated assembly of
   the scraped text otherwise.

If the live scrape itself fails (no network, blocked, timeout, non-2xx
response), the pipeline falls back to a small set of local fixture HTML
pages for a fictional demo company, so the whole thing still runs and
produces a real brochure offline.

## Architecture

```
                     ┌───────────────────────┐
                     │   company homepage URL │
                     └───────────┬────────────┘
                                  │
                     try: live HTTP request
                                  │  (requests + timeout)
                     ┌────────────▼────────────┐        fails (network /
                     │   scraper.fetch_page()   │───────►  blocked / timeout)
                     │  BeautifulSoup: visible   │                │
                     │  text + internal links    │                ▼
                     └────────────┬─────────────┘   scraper.parse_local_page()
                                  │                  on fixtures/*.html
                                  │                  (fictional "NimbusWorks")
                                  ▼                                │
                     ┌────────────────────────────┐◄───────────────┘
                     │ generator.select_relevant_  │
                     │ links(links)                │
                     │  • OPENAI_API_KEY set? → LLM │
                     │    JSON classification       │
                     │  • else → keyword filter      │
                     │    (about/product/career/...) │
                     └────────────┬─────────────────┘
                                  ▼
                     scraper.fetch_relevant_pages()
                     (or local fixture files, same parser)
                                  ▼
                     ┌────────────────────────────┐
                     │ generator.write_brochure()  │
                     │  • LLM → prompted brochure   │
                     │  • else → templated assembly │
                     │    from scraped headings /    │
                     │    first paragraphs           │
                     └────────────┬─────────────────┘
                                  ▼
                        Markdown brochure (displayed
                        in the notebook, printed to stdout)
```

**Design principle:** `scraper.py` only knows how to fetch and parse HTML —
it has no idea what an LLM is. `generator.py` owns both "intelligence"
steps (link relevance, brochure writing) and is the only module that
touches `os.environ["OPENAI_API_KEY"]`. Every LLM call is wrapped in
`try/except`, so a missing key, a network-less sandbox, a rate limit, or a
malformed response all degrade to the fallback path instead of crashing the
pipeline — and each path prints which one it took.

## Tech Stack

| Concern              | Choice                                   |
|-----------------------|-------------------------------------------|
| HTTP fetching          | `requests`                                |
| HTML parsing           | `beautifulsoup4`                          |
| Link classification    | OpenAI Chat Completions (JSON mode) → keyword-filter fallback |
| Brochure copywriting   | OpenAI Chat Completions → templated-text fallback |
| Demo / orchestration   | Jupyter notebook (`notebook.ipynb`)       |
| Offline fixtures       | Hand-written local HTML for a fictional company |

## Setup

```bash
cd ai-brochure-generator
pip install -r requirements.txt

# optional — enables the real LLM paths instead of the fallbacks
export OPENAI_API_KEY=sk-...
```

No API key is required to run anything in this repo; without one, every
stage automatically uses its fallback implementation.

## Usage

### As a library

```python
import scraper
import generator

home = scraper.fetch_page("https://example-company.com")
relevant_links, link_method = generator.select_relevant_links(
    home.links, company_name="Example Co"
)

pages = {"Home": home}
pages.update(scraper.fetch_relevant_pages(relevant_links))

brochure_markdown, brochure_method = generator.write_brochure(
    "Example Co", pages
)
print(brochure_markdown)
```

### Notebook (recommended — shows every stage's output)

```bash
jupyter notebook notebook.ipynb
```

or re-run and re-bake outputs from a clean state:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

`notebook.ipynb` is committed **with its outputs already baked in** — you
can read the whole pipeline's behavior (including the generated brochure)
directly on GitHub without executing anything.

## Example Walkthrough

This is the exact output of `notebook.ipynb` as committed — run with no
`OPENAI_API_KEY` and no route to the public internet, i.e. both fallback
paths, on both stages, exercised for real.

**Stage 1 — live scrape attempt:**

```
Attempting live scrape of https://www.anthropic.com ...
Live scrape FAILED: Could not fetch 'https://www.anthropic.com': ...
Falling back to local fixture pages (fictional demo company 'NimbusWorks').

SOURCE USED : FIXTURE
COMPANY     : NimbusWorks
HOMEPAGE URL: https://www.nimbusworks.example/home.html
LINKS FOUND : 8 internal links
```

**Stage 2 — link relevance (keyword fallback, no API key):**

```
LINK RELEVANCE METHOD: keyword-fallback

KEPT as relevant (3):
  + Link('About Us' -> https://www.nimbusworks.example/about.html)
  + Link('Products' -> https://www.nimbusworks.example/products.html)
  + Link('Careers' -> https://www.nimbusworks.example/careers.html)

FILTERED OUT as not brochure-relevant (5):
  - Link('Home' -> https://www.nimbusworks.example/)
  - Link('Blog' -> https://www.nimbusworks.example/blog.html)
  - Link('Privacy Policy' -> https://www.nimbusworks.example/privacy.html)
  - Link('Terms of Service' -> https://www.nimbusworks.example/terms.html)
  - Link('Login' -> https://www.nimbusworks.example/login.html)
```

**Stage 4 — the generated brochure (templated fallback, no API key):**

> ### NimbusWorks — *fictional demo company, not a real brand*
>
> **Company Overview**
> NimbusWorks was founded in 2019 by a small team of infrastructure
> engineers who were tired of watching good releases get stuck behind
> manual approval steps and brittle deploy scripts. What started as an
> internal tool at a mid-size fintech company became NimbusWorks: a
> standalone platform for release automation.
>
> **What They Do**
> - NimbusFlow — Release Orchestration
> - NimbusWatch — Deployment Observability
> - NimbusOn-Call — Incident Response
>
> **Culture & Careers**
> We're a remote-first team of about 60 people who care more about
> shipped, working software than about which time zone you're in. We hire
> for ownership: everyone at NimbusWorks, from support to engineering, is
> trusted to make judgment calls without three layers of sign-off.
>
> **Get In Touch**
> Interested in NimbusWorks? Visit nimbusworks.example to learn more and
> get in touch.

With `OPENAI_API_KEY` set and network access available, the same run would
instead scrape `https://www.anthropic.com` live, use the LLM to classify
its links, and generate genuinely written (not templated) marketing copy —
the code path is identical, only the two `try/except` branches differ.

## Limitations & Future Work

- **Keyword fallback is naive.** It matches substrings in link text/URL and
  can't disambiguate context an LLM would catch (e.g., a "Team" link that's
  actually a sports team page on an unrelated site).
- **Templated brochure fallback is intentionally literal.** It only ever
  echoes scraped text (first paragraph, heading-like lines) rather than
  synthesizing new copy, so it can read a little mechanical — that's the
  tradeoff for never inventing facts when there's no LLM to ground it.
- **No JavaScript rendering.** Pages that inject their nav or main content
  via client-side JS (SPA-style sites) will scrape as mostly empty; a
  headless-browser fetch (Playwright/Selenium) would be a natural upgrade.
- **Single-page-per-section assumption.** The pipeline expects roughly one
  "About" page, one "Products" page, etc.; a site that splits products
  across many sub-pages would need the link relevance step to return more
  candidates and the brochure step to summarize across all of them.
- **No caching/rate-limiting.** Repeated runs against the same site re-fetch
  and re-classify everything; adding a simple on-disk cache would make
  iterating on prompts much cheaper.
- **Future work:** streaming brochure generation, a "tone" parameter
  (formal/playful/technical), PDF export, and multi-page brochures that
  keep going through pagination instead of a single link-classification pass.
