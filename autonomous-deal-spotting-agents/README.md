# Autonomous Deal-Spotting Multi-Agent System

A small multi-agent pipeline that monitors a simulated marketplace feed, estimates a fair
price for every listing from its text description, flags genuine bargains, and composes an
alert for each one found — all runnable locally with no paid API key.

## Overview

Four single-responsibility agents are chained into one linear pipeline:

1. **Scanner Agent** — simulates a live marketplace feed of listings (description +
   listed price), planting a handful of deliberate bargains among mostly fairly-priced
   items, so the pipeline has real positives to discover.
2. **Pricing / Valuation Agent** — estimates a fair price for each listing from its
   description alone, using a TF-IDF + Ridge regression model trained locally on a
   synthetic training set (the same "fine-tuned price model" spirit as a standalone
   price-prediction project, reimplemented here as its own self-contained model).
3. **Deal-Spotting / Decision Agent** — compares `listed_price` vs. `estimated_fair_price`
   and flags anything discounted 30%+ below fair value as a "deal".
4. **Notifier Agent** — composes a short alert for every flagged deal. Uses an LLM
   (OpenAI) for a punchy one-liner if `OPENAI_API_KEY` is set, otherwise falls back to a
   deterministic f-string template — no key required to run the pipeline.

No paid API key is required for the core pipeline to run end-to-end; the LLM path is a
pure enhancement to the Notifier Agent's message wording.

## Architecture

```
                 ┌───────────────────┐
                 │   Scanner Agent    │  simulates a feed of 30-50 listings,
                 │  (synthetic feed)  │  plants a handful of real bargains
                 └─────────┬─────────┘
                           │ List[Listing(description, listed_price)]
                           ▼
                 ┌───────────────────┐
                 │  Valuation Agent   │  TF-IDF + Ridge regression,
                 │ (fair-price model) │  trained on synthetic description→price data
                 └─────────┬─────────┘
                           │ estimated_fair_price per listing
                           ▼
                 ┌───────────────────┐
                 │  Decision Agent    │  flags listing as "deal" when
                 │ (deal spotting)    │  discount >= 30% of fair value
                 └─────────┬─────────┘
                           │ List[DealAssessment] (flagged only)
                           ▼
                 ┌───────────────────┐
                 │  Notifier Agent    │  LLM one-liner if OPENAI_API_KEY set,
                 │  (alert composer)  │  else f-string fallback template
                 └─────────┬─────────┘
                           │
                           ▼
                 printed / returned alerts
```

Orchestration is a plain Python function (`run_pipeline()` in `agents.py`) that calls each
agent in sequence — no heavyweight agent framework is needed for this linear a hand-off.

## Tech Stack

- Python 3.11
- pandas — feed / results tables
- scikit-learn — `TfidfVectorizer` + `Ridge` regression (Valuation Agent)
- openai — optional LLM notifier path (only used if `OPENAI_API_KEY` is set)
- Jupyter / nbconvert — executable notebook walkthrough

## Setup

```bash
cd autonomous-deal-spotting-agents
pip install -r requirements.txt
```

No API key is required. To enable LLM-written alerts, optionally set:

```bash
export OPENAI_API_KEY=sk-...
```

## Usage

Run the full pipeline from the command line:

```bash
python agents.py
```

Or open the executable walkthrough:

```bash
jupyter notebook notebook.ipynb
```

To re-run and re-bake the notebook's outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

`run_pipeline()` in `agents.py` can also be imported and called directly, e.g.:

```python
from agents import run_pipeline
results_df = run_pipeline(n_listings=40, n_bargains=6, discount_threshold=0.30)
```

## Example Walkthrough (real run output)

A real run scanned **40 simulated listings** (6 deliberately planted as bargains) and
flagged **9 deals** at the 30%-below-fair-value threshold. All 6 planted bargains were
recovered (100% recall), plus 3 additional listings flagged due to normal valuation-model
noise. Sample alerts, using the no-API-key fallback notifier:

```
🔥 Deal Alert: Parrot quadcopter drone for sale listed at $186.37, est. fair value $439.53 (58% off)
🔥 Deal Alert: Fender guitar for sale listed at $144.44, est. fair value $334.95 (57% off)
🔥 Deal Alert: Sony PlayStation game console for sale listed at $257.46, est. fair value $466.34 (45% off)
```

The Valuation Agent's TF-IDF + Ridge model was trained on 600 synthetic
description→price examples, reaching a training MAE of **$61.07** (against fair prices
ranging roughly $200–$1,500 across categories) — sensible for a lightweight, locally
trained, description-only estimator.

Full results, agent-by-agent, are baked into `notebook.ipynb`.

## Limitations & Future Work

- **Synthetic data only** — the feed and training set are generated from a fixed template
  catalogue; a production system would need real marketplace listings and messier,
  free-text descriptions.
- **Real marketplace API integration** — swap the Scanner Agent for connectors to actual
  marketplaces (eBay, Craigslist, Facebook Marketplace APIs/scrapers) to monitor live
  listings instead of a simulated feed.
- **Continuous polling / scheduling** — run the pipeline on a schedule (cron, an async
  worker, or a message queue) so new listings are evaluated as they appear, with
  deduplication against previously-seen listings.
- **Smarter valuation** — incorporate structured features (condition, age, seller rating,
  image-based condition assessment) alongside text, or fine-tune a stronger regressor /
  embedding-based similarity search over historical sold prices, rather than TF-IDF
  bag-of-words alone.
- **Notification delivery** — the current Notifier Agent only composes alert text;
  wiring it to email/SMS/push/webhook delivery would complete the "notify" step.
- **Threshold tuning / false positives** — the fixed 30% discount threshold is a simple
  heuristic; a production system would want confidence-aware flagging (e.g. only alert
  when the valuation model is also confident) to reduce false positives from valuation
  noise.
