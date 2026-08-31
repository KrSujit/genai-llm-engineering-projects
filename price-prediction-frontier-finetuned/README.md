# Price Prediction: Frontier LLM vs. Fine-Tuned Open-Source Model

Predicts a product's price in USD from a short free-text description, and compares two architectures for doing it:

1. **Fine-tuned / traditional ML approach** — TF-IDF text vectorization + a `scikit-learn` `Ridge` regressor, trained locally on a labeled train split.
2. **Frontier LLM zero-shot approach** — a few-shot prompt sent to an OpenAI model, asking it to estimate the price directly from the description with no training step.

Both approaches are evaluated on the **same held-out test split** with the **same metrics** (MAE, RMSE), so the comparison is apples-to-apples. The project is designed to be genuinely runnable end-to-end **without a paid API key** — see [How the "frontier" path works without a key](#how-the-frontier-path-works-without-a-key) below.

## Overview

This is a portfolio project exploring a question that comes up constantly in real GenAI system design: *when should you reach for a frontier LLM with a clever prompt, and when is a small, cheap, locally-trained model the better (and far cheaper) choice?* Price estimation from short text is a good testbed — it's a regression problem with a strong lexical signal (item type, quality words like "premium" or "refurbished") that a lightweight TF-IDF + linear model can pick up efficiently, while a frontier LLM can, in principle, reason more broadly about world pricing without ever seeing this dataset.

## Architecture

```
data/products.csv
        │
        ▼
generate_data.py  ──►  synthetic dataset (~220 rows, 4 categories)
        │
        ▼
model.py: load_and_split()  ──►  75/25 stratified train/test split
        │
        ├──► train_finetuned_model()          Approach 1
        │     TfidfVectorizer(1-2 grams)
        │     → Ridge regression on log1p(price)
        │     → predict_finetuned() (expm1 inverse)
        │
        └──► frontier_llm_predict()           Approach 2
              if OPENAI_API_KEY set:
                  few-shot prompt → OpenAI chat completion → parsed price
              else:
                  heuristic_baseline_predict()
                  (category-keyword detection → train-set category
                   mean price, adjusted by quality-word matches)
        │
        ▼
evaluate() → MAE, RMSE for both approaches on the identical test set
        │
        ▼
notebook.ipynb: comparison table + matplotlib chart (baked-in outputs)
```

## Tech Stack

- **Python 3.11**
- **pandas / numpy** — data generation and manipulation
- **scikit-learn** — `TfidfVectorizer`, `Ridge`, `train_test_split`, metrics
- **matplotlib** — comparison bar chart + predicted-vs-actual scatter
- **openai** (Python SDK) — real zero-shot calls when `OPENAI_API_KEY` is present
- **Jupyter / nbconvert** — the executed, output-baked notebook

## Setup

```bash
cd price-prediction-frontier-finetuned
pip install -r requirements.txt
```

Optional, to exercise genuine LLM zero-shot predictions instead of the local heuristic fallback:

```bash
export OPENAI_API_KEY="sk-..."
```

No key is required for anything else in this project — the dataset generation, the fine-tuned model, evaluation, and the notebook all run fully locally.

## Usage

Regenerate the dataset (already included at `data/products.csv`, seeded for reproducibility):

```bash
python generate_data.py
```

Run the end-to-end comparison from the command line:

```bash
python model.py
```

Run / re-run the full notebook (generates the baked-in outputs, including the chart):

```bash
jupyter nbconvert --to notebook --execute --inplace notebook.ipynb
```

## Example Walkthrough

`data/products.csv` holds 220 synthetic product listings across **electronics, furniture, kitchenware, and books**, each with a short description and a true price generated from a per-item base price, a quality/condition modifier (e.g. *"premium"*, *"refurbished"*), and Gaussian noise — meant to mimic the messiness of real marketplace listings while keeping a genuine underlying price signal in the text.

The data is split 75/25 (stratified by category: 165 train / 55 test rows, `random_state=42`).

**Fine-tuned approach (TF-IDF + Ridge, trained on the 165-row train split):**

| Metric | Value |
|---|---|
| MAE  | **$74.87** |
| RMSE | **$164.43** |

**Frontier LLM zero-shot approach (this run: no `OPENAI_API_KEY` set → local heuristic fallback):**

| Metric | Value |
|---|---|
| MAE  | **$90.92** |
| RMSE | **$155.44** |

These are the real, measured numbers from executing `notebook.ipynb` on this dataset — not estimates. The fine-tuned model wins on MAE (typical-case error) and tracks high-priced items (electronics, furniture) noticeably better, visible in the predicted-vs-actual scatter in the notebook, because it has actually learned item-specific and quality-word signal from labeled examples rather than falling back to a single category average. The heuristic's slightly lower RMSE reflects that it never predicts wildly, since it can only output one of a handful of category-average-derived values — it just also never predicts *well* on high-priced outliers.

### How the "frontier" path works without a key

`model.py`'s `frontier_llm_predict()` always tries the real path first: it builds a 4-example few-shot prompt and calls `OpenAI().chat.completions.create(...)` using `OPENAI_API_KEY` from the environment. When no key is present (as in this repo's baked notebook run), it transparently falls back to `heuristic_baseline_predict()` — a simple, clearly-commented, non-LLM keyword/category-average baseline — so the full comparison pipeline still runs for free, end-to-end. Set `OPENAI_API_KEY` and re-run; the exact same function call will exercise a genuine LLM zero-shot prediction instead, no code changes required.

## Limitations & Future Work

- **The "frontier" comparison used the local heuristic fallback, not a real LLM**, since this environment has no API key. The code path for genuine zero-shot GPT-4o-mini (or similar) calls is fully implemented in `model.py::_call_openai` and is ready to run — a natural next step is to re-run the notebook with a key configured and report the real LLM numbers alongside these.
- **Dataset is synthetic**, generated programmatically rather than scraped from a real marketplace. A larger, real-world dataset (e.g. eBay/Amazon listings, or the classic "Pricer" datasets used in LLM fine-tuning courses) would give a more realistic and challenging benchmark.
- **"Fine-tuned" here means a fine-tuned traditional ML pipeline (TF-IDF + Ridge), not a fine-tuned LLM.** A natural extension is to actually fine-tune (or LoRA-tune) a small open-source LLM (e.g. Llama 3 8B, Mistral 7B, or Qwen2.5) on the same train split and compare it against both the Ridge baseline and true frontier zero-shot — closing the loop on the course's original "frontier vs. fine-tuned open-source LLM" framing.
- **Model choice for the fine-tuned baseline is intentionally simple** (linear Ridge over TF-IDF). Gradient-boosted trees (e.g. `RandomForestRegressor`, `XGBoost`) or embedding-based features (e.g. sentence-transformer embeddings instead of TF-IDF) would likely improve accuracy further and are easy swaps in `model.py::train_finetuned_model`.
- **No hyperparameter tuning** was performed (fixed `alpha=1.0` for Ridge); a cross-validated grid/random search over `alpha` and TF-IDF `ngram_range`/`min_df` would likely tighten the MAE/RMSE further.
