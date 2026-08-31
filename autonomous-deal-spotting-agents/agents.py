"""
Autonomous Deal-Spotting Multi-Agent System
=============================================

Four small, single-responsibility "agents" wired into one linear pipeline:

    Scanner Agent  ->  Valuation Agent  ->  Decision Agent  ->  Notifier Agent

1. ScannerAgent   - simulates a live marketplace feed of listings (description
                     + listed_price), injecting a handful of genuine bargains
                     among a majority of fairly-priced items.
2. ValuationAgent - estimates a *fair* price for a listing from its text
                     description alone, using a TF-IDF + Ridge regression
                     model trained on a synthetic, self-contained training
                     set (no cross-project imports).
3. DecisionAgent  - compares listed_price vs. estimated fair_price and flags
                     anything discounted more than a configurable threshold
                     (default 30%) as a "deal".
4. NotifierAgent  - composes a short alert for every flagged deal. Uses the
                     OpenAI API for a punchy one-liner if OPENAI_API_KEY is
                     set, otherwise falls back to a deterministic f-string
                     template (no key required for the pipeline to run).

Everything below runs fully offline with no API key. Run this file directly
to execute the full pipeline end-to-end:

    python agents.py
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from typing import List, Optional

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Shared product catalogue used by both the Scanner Agent (to build the live
# feed) and, indirectly, the Valuation Agent's training-set generator. Each
# category has a base price, a set of brand tiers (with price multipliers)
# and condition modifiers, so descriptions carry genuine price signal that a
# text model can learn from.
# ---------------------------------------------------------------------------

CATEGORIES = {
    "laptop": {
        "base_price": 900,
        "nouns": ["laptop", "notebook computer", "ultrabook"],
        "brands": {"Dell": 1.0, "HP": 0.9, "Lenovo": 0.95, "Apple MacBook": 1.6, "Asus": 0.85},
        "specs": ["16GB RAM, 512GB SSD", "8GB RAM, 256GB SSD", "32GB RAM, 1TB SSD", "quad-core CPU, backlit keyboard"],
    },
    "smartphone": {
        "base_price": 600,
        "nouns": ["smartphone", "phone", "mobile handset"],
        "brands": {"Samsung Galaxy": 1.0, "Apple iPhone": 1.5, "Google Pixel": 1.05, "OnePlus": 0.8, "Motorola": 0.6},
        "specs": ["128GB storage, dual SIM", "256GB storage, 5G", "64GB storage", "triple camera system"],
    },
    "camera": {
        "base_price": 750,
        "nouns": ["camera", "mirrorless camera", "DSLR camera"],
        "brands": {"Canon": 1.0, "Nikon": 0.95, "Sony": 1.1, "Fujifilm": 1.05, "Panasonic": 0.85},
        "specs": ["24MP sensor, kit lens included", "with extra battery and bag", "4K video, weather sealed", "body only"],
    },
    "bicycle": {
        "base_price": 500,
        "nouns": ["bicycle", "mountain bike", "road bike"],
        "brands": {"Trek": 1.1, "Giant": 1.0, "Specialized": 1.2, "Schwinn": 0.7, "Cannondale": 1.15},
        "specs": ["21-speed, disc brakes", "carbon frame", "aluminum frame, recently tuned", "with rack and lights"],
    },
    "guitar": {
        "base_price": 400,
        "nouns": ["electric guitar", "acoustic guitar", "guitar"],
        "brands": {"Fender": 1.2, "Gibson": 1.6, "Yamaha": 0.8, "Ibanez": 0.9, "Squier": 0.55},
        "specs": ["hard case included", "solid spruce top", "with gig bag and strap", "recently set up and restrung"],
    },
    "watch": {
        "base_price": 300,
        "nouns": ["watch", "wristwatch", "smartwatch"],
        "brands": {"Seiko": 1.0, "Citizen": 0.95, "Apple Watch": 1.5, "Fossil": 0.7, "Garmin": 1.1},
        "specs": ["stainless steel band", "with original box and papers", "sapphire crystal glass", "GPS and heart-rate monitor"],
    },
    "sofa": {
        "base_price": 650,
        "nouns": ["sofa", "sectional sofa", "loveseat"],
        "brands": {"IKEA": 0.6, "Ashley": 0.9, "West Elm": 1.3, "La-Z-Boy": 1.0, "Wayfair": 0.75},
        "specs": ["3-seater, fabric upholstery", "leather finish", "with removable cushion covers", "minor wear, pet-free home"],
    },
    "television": {
        "base_price": 550,
        "nouns": ["television", "smart TV", "OLED TV"],
        "brands": {"Samsung": 1.05, "LG": 1.1, "Sony": 1.15, "TCL": 0.7, "Vizio": 0.75},
        "specs": ["55-inch, 4K HDR", "65-inch, includes wall mount", "43-inch, remote included", "smart TV, voice remote"],
    },
    "drone": {
        "base_price": 450,
        "nouns": ["drone", "quadcopter drone"],
        "brands": {"DJI": 1.3, "Parrot": 0.85, "Autel": 1.0, "Holy Stone": 0.5},
        "specs": ["4K camera, 2 extra batteries", "GPS return-to-home", "foldable, carrying case included", "beginner friendly, spare props"],
    },
    "console": {
        "base_price": 400,
        "nouns": ["game console", "gaming console"],
        "brands": {"Sony PlayStation": 1.1, "Microsoft Xbox": 1.0, "Nintendo Switch": 0.85},
        "specs": ["1TB storage, 2 controllers", "with 5 games bundled", "digital edition", "OLED model, dock included"],
    },
}

CONDITIONS = {
    "brand new, sealed in box": 1.15,
    "like new, barely used": 1.05,
    "good condition, light wear": 0.95,
    "used, works perfectly": 0.85,
    "fair condition, some cosmetic wear": 0.7,
}

FILLER_PHRASES = [
    "Selling because I upgraded.",
    "No longer needed, moving out of state.",
    "Great deal for a quick sale this weekend.",
    "Smoke-free, pet-free household.",
    "Comes from original owner.",
    "Priced to sell fast, first come first served.",
    "Local pickup preferred, cash only.",
    "Message me with any questions.",
]


def _build_description(rng: random.Random, category: str) -> tuple[str, str, float]:
    """Builds one realistic listing description for a category.

    Returns (description, brand_name, true_fair_price) where true_fair_price
    is the *ground-truth* fair value implied by the category/brand/condition
    combination (used to generate prices, and, for training data only, as
    the regression target). The Decision Agent never sees this value for the
    live scanned feed -- it only sees the Valuation Agent's *estimate*.
    """
    cat = CATEGORIES[category]
    brand, brand_mult = rng.choice(list(cat["brands"].items()))
    noun = rng.choice(cat["nouns"])
    spec = rng.choice(cat["specs"])
    condition_text, cond_mult = rng.choice(list(CONDITIONS.items()))
    filler = rng.choice(FILLER_PHRASES)

    description = (
        f"{brand} {noun} for sale. {spec}. Condition: {condition_text}. {filler}"
    )

    noise = rng.uniform(0.95, 1.05)
    true_fair_price = round(cat["base_price"] * brand_mult * cond_mult * noise, 2)
    return description, brand, true_fair_price


# ---------------------------------------------------------------------------
# 1. SCANNER AGENT
# ---------------------------------------------------------------------------

@dataclass
class Listing:
    listing_id: int
    category: str
    description: str
    listed_price: float
    true_fair_price: float  # ground truth, hidden from downstream agents
    is_planted_bargain: bool = False


class ScannerAgent:
    """Simulates a marketplace feed of deal listings.

    Most listings are priced close to their true fair value (normal market
    noise). A handful are deliberately planted as genuine bargains, priced
    well below fair value, so the pipeline has real positives to discover.
    """

    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = random.Random(seed)

    def scan_feed(self, n_listings: int = 40, n_bargains: int = 6) -> List[Listing]:
        assert n_bargains < n_listings
        categories = list(CATEGORIES.keys())
        bargain_slots = set(self.rng.sample(range(n_listings), n_bargains))

        listings: List[Listing] = []
        for i in range(n_listings):
            category = self.rng.choice(categories)
            description, brand, true_fair_price = _build_description(self.rng, category)

            is_bargain = i in bargain_slots
            if is_bargain:
                # Deliberately underpriced: 35%-60% of true fair value.
                listed_price = round(true_fair_price * self.rng.uniform(0.35, 0.60), 2)
            else:
                # Normal market noise around fair value (some slightly under,
                # some slightly over -- but not enough to count as a deal).
                listed_price = round(true_fair_price * self.rng.uniform(0.85, 1.20), 2)

            listings.append(
                Listing(
                    listing_id=i + 1,
                    category=category,
                    description=description,
                    listed_price=listed_price,
                    true_fair_price=true_fair_price,
                    is_planted_bargain=is_bargain,
                )
            )
        return listings


# ---------------------------------------------------------------------------
# 2. PRICING / VALUATION AGENT
# ---------------------------------------------------------------------------

class ValuationAgent:
    """Estimates a fair price for a listing from its description text.

    A TF-IDF vectorizer + Ridge regression model is trained on a synthetic,
    self-contained training set (description -> true fair price) generated
    from the same product catalogue used by the Scanner Agent. This mirrors
    the "fine-tuned price model" idea from the price-prediction project,
    reimplemented here as its own self-contained model (no cross-project
    imports).
    """

    def __init__(self, seed: int = RANDOM_SEED):
        self.seed = seed
        self.model: Optional[Pipeline] = None
        self.train_mae_: Optional[float] = None

    def _generate_training_set(self, n_samples: int = 600) -> pd.DataFrame:
        rng = random.Random(self.seed + 1)  # different stream than the scanner
        categories = list(CATEGORIES.keys())
        rows = []
        for _ in range(n_samples):
            category = rng.choice(categories)
            description, brand, true_fair_price = _build_description(rng, category)
            # Training listings are priced at (near) fair value with small
            # noise -- this is a "market comps" dataset, not the live feed.
            observed_price = round(true_fair_price * rng.uniform(0.97, 1.03), 2)
            rows.append({"description": description, "price": observed_price})
        return pd.DataFrame(rows)

    def train(self, n_samples: int = 600) -> "ValuationAgent":
        train_df = self._generate_training_set(n_samples)

        self.model = Pipeline(
            steps=[
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=2000)),
                ("regressor", Ridge(alpha=2.0, random_state=self.seed)),
            ]
        )
        self.model.fit(train_df["description"], train_df["price"])

        preds = self.model.predict(train_df["description"])
        self.train_mae_ = float((preds - train_df["price"]).abs().mean())
        return self

    def estimate_fair_price(self, description: str) -> float:
        if self.model is None:
            raise RuntimeError("ValuationAgent.train() must be called before estimating prices.")
        pred = float(self.model.predict([description])[0])
        return round(max(pred, 1.0), 2)

    def estimate_batch(self, listings: List[Listing]) -> List[float]:
        descriptions = [l.description for l in listings]
        preds = self.model.predict(descriptions)
        return [round(max(p, 1.0), 2) for p in preds]


# ---------------------------------------------------------------------------
# 3. DEAL-SPOTTING / DECISION AGENT
# ---------------------------------------------------------------------------

@dataclass
class DealAssessment:
    listing: Listing
    estimated_fair_price: float
    discount_pct: float
    is_deal: bool


class DecisionAgent:
    """Flags a listing as a "deal" when listed_price is discounted by more
    than `discount_threshold` relative to the Valuation Agent's estimated
    fair price."""

    def __init__(self, discount_threshold: float = 0.30):
        self.discount_threshold = discount_threshold

    def assess(self, listing: Listing, estimated_fair_price: float) -> DealAssessment:
        discount_pct = (estimated_fair_price - listing.listed_price) / estimated_fair_price
        is_deal = discount_pct >= self.discount_threshold
        return DealAssessment(
            listing=listing,
            estimated_fair_price=estimated_fair_price,
            discount_pct=round(discount_pct * 100, 1),
            is_deal=is_deal,
        )

    def assess_batch(self, listings: List[Listing], estimated_fair_prices: List[float]) -> List[DealAssessment]:
        return [
            self.assess(listing, fair_price)
            for listing, fair_price in zip(listings, estimated_fair_prices)
        ]


# ---------------------------------------------------------------------------
# 4. NOTIFIER AGENT
# ---------------------------------------------------------------------------

class NotifierAgent:
    """Composes a short alert message for each flagged deal.

    If OPENAI_API_KEY is set in the environment, an LLM call writes a punchy
    one-line alert. Otherwise (the default, no-key path used throughout this
    project's real run) a deterministic f-string template is used -- this is
    the FALLBACK path and requires no external API access.
    """

    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model
        self.api_key = os.environ.get("OPENAI_API_KEY")
        self._client = None
        if self.api_key:
            try:
                from openai import OpenAI  # local import: optional dependency path
                self._client = OpenAI(api_key=self.api_key)
            except Exception:
                self._client = None

    def compose_alert(self, assessment: DealAssessment) -> str:
        listing = assessment.listing
        if self._client is not None:
            try:
                return self._compose_with_llm(assessment)
            except Exception as exc:  # network/API errors -> fall back gracefully
                return self._compose_fallback(assessment, note=f"(LLM call failed: {exc})")
        return self._compose_fallback(assessment)

    def _compose_with_llm(self, assessment: DealAssessment) -> str:
        listing = assessment.listing
        prompt = (
            "Write one punchy, single-sentence deal alert (max 25 words) for a "
            "bargain-hunting app. Include the discount percentage. No markdown.\n\n"
            f"Item: {listing.description}\n"
            f"Listed price: ${listing.listed_price}\n"
            f"Estimated fair value: ${assessment.estimated_fair_price}\n"
            f"Discount: {assessment.discount_pct}%"
        )
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=60,
            temperature=0.7,
        )
        return response.choices[0].message.content.strip()

    @staticmethod
    def _compose_fallback(assessment: DealAssessment, note: str = "") -> str:
        # --- FALLBACK PATH: used whenever OPENAI_API_KEY is not set ---------
        listing = assessment.listing
        msg = (
            f"\U0001F525 Deal Alert: {listing.description.split('.')[0]} listed at "
            f"${listing.listed_price:.2f}, est. fair value ${assessment.estimated_fair_price:.2f} "
            f"({assessment.discount_pct:.0f}% off)"
        )
        return f"{msg} {note}".strip()

    def notify_batch(self, assessments: List[DealAssessment]) -> List[str]:
        return [self.compose_alert(a) for a in assessments if a.is_deal]


# ---------------------------------------------------------------------------
# ORCHESTRATION: run all four agents in sequence over the simulated feed
# ---------------------------------------------------------------------------

def run_pipeline(
    n_listings: int = 40,
    n_bargains: int = 6,
    discount_threshold: float = 0.30,
    seed: int = RANDOM_SEED,
    verbose: bool = True,
) -> pd.DataFrame:
    """Runs Scanner -> Valuation -> Decision -> Notifier end-to-end and
    returns a DataFrame with one row per scanned listing (flagged or not)."""

    # 1. Scanner Agent: simulate the live feed
    scanner = ScannerAgent(seed=seed)
    listings = scanner.scan_feed(n_listings=n_listings, n_bargains=n_bargains)

    # 2. Valuation Agent: train locally, then estimate fair price per listing
    valuation = ValuationAgent(seed=seed)
    valuation.train()
    estimated_prices = valuation.estimate_batch(listings)

    # 3. Decision Agent: flag deals
    decision = DecisionAgent(discount_threshold=discount_threshold)
    assessments = decision.assess_batch(listings, estimated_prices)

    # 4. Notifier Agent: compose an alert for every flagged deal
    notifier = NotifierAgent()
    flagged = [a for a in assessments if a.is_deal]
    alerts = {a.listing.listing_id: notifier.compose_alert(a) for a in flagged}

    rows = []
    for a in assessments:
        rows.append(
            {
                "listing_id": a.listing.listing_id,
                "category": a.listing.category,
                "description": a.listing.description,
                "listed_price": a.listing.listed_price,
                "estimated_fair_price": a.estimated_fair_price,
                "true_fair_price": a.listing.true_fair_price,
                "discount_pct": a.discount_pct,
                "planted_bargain": a.listing.is_planted_bargain,
                "is_deal": a.is_deal,
                "alert": alerts.get(a.listing.listing_id, ""),
            }
        )
    results_df = pd.DataFrame(rows)

    if verbose:
        n_flagged = int(results_df["is_deal"].sum())
        print(f"Scanned {n_listings} listings. Valuation model train MAE: ${valuation.train_mae_:.2f}")
        print(f"Flagged {n_flagged} deals (discount >= {discount_threshold*100:.0f}%).\n")
        for _, row in results_df[results_df["is_deal"]].sort_values("discount_pct", ascending=False).iterrows():
            print(f"[Listing #{row.listing_id}] {row.alert}")

    return results_df


if __name__ == "__main__":
    run_pipeline()
