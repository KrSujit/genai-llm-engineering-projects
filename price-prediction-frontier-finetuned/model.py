"""
model.py
--------
Two price-prediction approaches evaluated on the same train/test split:

1. `train_finetuned_model` / `predict_finetuned`
   The "fine-tuned open-source" approach: TF-IDF vectorization of the
   product description + a scikit-learn Ridge regressor (log-price target
   to keep the model well-behaved across a wide price range). This is a
   real, fully-local, trained model - no API calls, no fabricated numbers.

2. `frontier_llm_predict`
   The "frontier LLM zero-shot" approach: builds a few-shot prompt and
   calls the OpenAI API (model configurable, default "gpt-4o-mini") to
   estimate a price straight from the description text, with no training
   step at all.

   IMPORTANT: if OPENAI_API_KEY is not set in the environment, this falls
   back to `heuristic_baseline_predict`, a simple keyword/category-average
   heuristic that stands in for "zero-shot" so the whole comparison still
   runs end-to-end with no paid API key. Swap in a real key and the exact
   same call path exercises genuine LLM zero-shot predictions - no code
   change needed.

Both paths are scored with the same metrics (MAE, RMSE) via `evaluate`.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer


# ---------------------------------------------------------------------------
# Data splitting
# ---------------------------------------------------------------------------
def load_and_split(csv_path: str, test_size: float = 0.25, random_state: int = 42):
    df = pd.read_csv(csv_path)
    train_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["category"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Approach 1: TF-IDF + Ridge regression (fine-tuned / traditional ML)
# ---------------------------------------------------------------------------
def train_finetuned_model(train_df: pd.DataFrame) -> Pipeline:
    """Trains a TF-IDF + Ridge pipeline on log(price) and returns the fitted
    pipeline. Predicting log-price keeps the model stable across the ~$5 to
    ~$1500 price range in this dataset and is inverted back to dollars at
    prediction time."""
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            ("ridge", Ridge(alpha=1.0, random_state=42)),
        ]
    )
    log_price = np.log1p(train_df["price"].values)
    pipeline.fit(train_df["description"], log_price)
    return pipeline


def predict_finetuned(pipeline: Pipeline, descriptions: pd.Series) -> np.ndarray:
    log_preds = pipeline.predict(descriptions)
    preds = np.expm1(log_preds)
    return np.clip(preds, 1.0, None)


# ---------------------------------------------------------------------------
# Approach 2: Frontier LLM zero-shot (with local heuristic fallback)
# ---------------------------------------------------------------------------
FEW_SHOT_EXAMPLES = [
    ("TopTech premium wireless earbuds in matte black finish.", 81.00),
    ("UrbanNest budget bedside nightstand for home or office use.", 76.00),
    ("KitchenPro professional-grade stand mixer with 1-year manufacturer warranty.", 297.00),
    ("ReadWell used, good condition paperback thriller in excellent condition.", 7.00),
]

SYSTEM_PROMPT = (
    "You are a pricing expert. Given a short product description, respond "
    "with ONLY a number: your best estimate of the item's price in US "
    "dollars. Do not include a dollar sign, currency code, or any words."
)


def _build_few_shot_prompt(description: str) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for example_desc, example_price in FEW_SHOT_EXAMPLES:
        messages.append({"role": "user", "content": example_desc})
        messages.append({"role": "assistant", "content": f"{example_price:.2f}"})
    messages.append({"role": "user", "content": description})
    return messages


def _call_openai(description: str, model: str = "gpt-4o-mini") -> float:
    """Real zero-shot call to a frontier LLM. Requires OPENAI_API_KEY."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model=model,
        messages=_build_few_shot_prompt(description),
        temperature=0,
        max_tokens=10,
    )
    text = response.choices[0].message.content.strip()
    match = re.search(r"[\d.]+", text.replace(",", ""))
    if not match:
        raise ValueError(f"Could not parse a price from LLM response: {text!r}")
    return float(match.group())


# --- Local, no-API-key fallback ------------------------------------------
# Category-average heuristic: detects the most likely category from
# keywords in the description and returns that category's mean training
# price, nudged by simple quality-word keyword matching. This is NOT a
# language model - it stands in for "zero-shot" so the notebook/scripts run
# for free, end-to-end, with no API key. Swap OPENAI_API_KEY in and
# `frontier_llm_predict` below will use `_call_openai` instead.
CATEGORY_KEYWORDS = {
    "electronics": [
        "earbuds", "speaker", "laptop", "smartphone", "tablet", "smartwatch",
        "monitor", "keyboard", "mouse", "webcam", "router", "power bank",
        "headphones", "graphics card", "ssd", "camera", "drone", "smart plug",
        "e-reader", "console", "bluetooth", "wireless", "4k", "hd",
    ],
    "furniture": [
        "chair", "table", "bookcase", "sofa", "bed frame", "wardrobe",
        "nightstand", "desk", "armchair", "stool", "tv stand", "cabinet",
        "lamp", "ottoman", "dining", "wood", "reclining",
    ],
    "kitchenware": [
        "knife", "cutting board", "blender", "toaster", "skillet", "mixing bowl",
        "coffee maker", "air fryer", "mixer", "food processor", "kettle",
        "cookware", "dinnerware", "wine glasses", "spatula",
    ],
    "books": [
        "novel", "paperback", "cookbook", "textbook", "biography", "self-help",
        "picture book", "graphic novel", "poetry", "travel guide", "hardcover",
    ],
}

POSITIVE_WORDS = [
    "premium", "professional-grade", "high-end", "limited edition",
    "noise-cancelling", "heavy-duty", "designer", "smart",
]
NEGATIVE_WORDS = [
    "budget", "refurbished", "entry-level", "used", "compact", "basic",
    "open-box", "second-hand",
]


@dataclass
class HeuristicBaseline:
    """Category-average heuristic fitted on the training split only."""

    category_avg_price: dict

    @classmethod
    def fit(cls, train_df: pd.DataFrame) -> "HeuristicBaseline":
        avg = train_df.groupby("category")["price"].mean().to_dict()
        return cls(category_avg_price=avg)

    def _detect_category(self, description: str) -> str | None:
        text = description.lower()
        scores = {}
        for category, keywords in CATEGORY_KEYWORDS.items():
            scores[category] = sum(1 for kw in keywords if kw in text)
        best_category = max(scores, key=scores.get)
        if scores[best_category] == 0:
            return None
        return best_category

    def predict_one(self, description: str) -> float:
        text = description.lower()
        category = self._detect_category(description)
        if category is not None and category in self.category_avg_price:
            base = self.category_avg_price[category]
        else:
            base = np.mean(list(self.category_avg_price.values()))

        multiplier = 1.0
        if any(w in text for w in POSITIVE_WORDS):
            multiplier *= 1.2
        if any(w in text for w in NEGATIVE_WORDS):
            multiplier *= 0.75

        return max(3.0, base * multiplier)

    def predict(self, descriptions: pd.Series) -> np.ndarray:
        return np.array([self.predict_one(d) for d in descriptions])


def heuristic_baseline_predict(train_df: pd.DataFrame, descriptions: pd.Series) -> np.ndarray:
    baseline = HeuristicBaseline.fit(train_df)
    return baseline.predict(descriptions)


def frontier_llm_predict(
    train_df: pd.DataFrame, descriptions: pd.Series, model: str = "gpt-4o-mini"
) -> tuple[np.ndarray, str]:
    """Returns (predictions, mode) where mode is 'llm' if a real API call
    was used, or 'heuristic-fallback' if no OPENAI_API_KEY was found."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        preds = heuristic_baseline_predict(train_df, descriptions)
        return preds, "heuristic-fallback"

    try:
        preds = np.array([_call_openai(d, model=model) for d in descriptions])
        return preds, "llm"
    except Exception as exc:  # pragma: no cover - network/key errors
        print(f"[frontier_llm_predict] OpenAI call failed ({exc}); "
              f"falling back to heuristic baseline.")
        preds = heuristic_baseline_predict(train_df, descriptions)
        return preds, "heuristic-fallback"


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate(y_true, y_pred) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse}


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(here, "data", "products.csv")

    train_df, test_df = load_and_split(csv_path)
    print(f"Train: {len(train_df)} rows | Test: {len(test_df)} rows")

    pipeline = train_finetuned_model(train_df)
    finetuned_preds = predict_finetuned(pipeline, test_df["description"])
    finetuned_metrics = evaluate(test_df["price"], finetuned_preds)
    print("Fine-tuned (TF-IDF + Ridge):", finetuned_metrics)

    frontier_preds, mode = frontier_llm_predict(train_df, test_df["description"])
    frontier_metrics = evaluate(test_df["price"], frontier_preds)
    print(f"Frontier LLM zero-shot [{mode}]:", frontier_metrics)
