"""
generate_data.py
-----------------
Creates a synthetic-but-realistic product-listing dataset for the price
prediction task: short free-text description -> true price (USD).

The dataset spans four categories (electronics, furniture, kitchenware,
books). Each category has a bank of item archetypes with a realistic base
price, plus a set of "quality" / "feature" modifiers (e.g. "premium",
"refurbished", "with Bluetooth") that multiply the base price. Gaussian
noise is added on top so the price is not a deterministic function of the
text (mirroring the messiness of real marketplace listings) but the
underlying signal (category + item type + quality words) is still strongly
predictive - which is exactly what lets a TF-IDF + regressor pipeline learn
something real.

Run directly to (re)write data/products.csv:
    python generate_data.py
"""

import random
from pathlib import Path

import pandas as pd

RANDOM_SEED = 42
N_ROWS = 220
OUT_PATH = Path(__file__).parent / "data" / "products.csv"

# ---------------------------------------------------------------------------
# Category item banks: (item_name, base_price)
# ---------------------------------------------------------------------------
ITEM_BANK = {
    "electronics": [
        ("wireless earbuds", 60),
        ("bluetooth speaker", 45),
        ("laptop computer", 750),
        ("smartphone", 550),
        ("10-inch tablet", 220),
        ("smartwatch", 180),
        ("27-inch monitor", 260),
        ("mechanical keyboard", 90),
        ("wireless mouse", 30),
        ("HD webcam", 55),
        ("dual-band router", 75),
        ("portable power bank", 35),
        ("over-ear headphones", 110),
        ("graphics card", 480),
        ("1TB external SSD", 120),
        ("4K action camera", 240),
        ("mini drone", 150),
        ("smart plug", 18),
        ("e-reader", 130),
        ("home gaming console", 400),
    ],
    "furniture": [
        ("ergonomic office chair", 220),
        ("solid wood dining table", 480),
        ("5-shelf bookcase", 140),
        ("3-seat fabric sofa", 650),
        ("glass coffee table", 160),
        ("queen bed frame", 380),
        ("2-door wardrobe", 340),
        ("bedside nightstand", 95),
        ("writing desk", 175),
        ("reclining armchair", 420),
        ("adjustable bar stool", 65),
        ("TV stand console", 130),
        ("metal filing cabinet", 110),
        ("adjustable floor lamp", 55),
        ("upholstered ottoman", 85),
    ],
    "kitchenware": [
        ("chef's knife", 35),
        ("bamboo cutting board", 20),
        ("countertop blender", 65),
        ("2-slice toaster", 28),
        ("cast iron skillet", 40),
        ("stainless mixing bowl set", 30),
        ("drip coffee maker", 55),
        ("digital air fryer", 90),
        ("stand mixer", 220),
        ("food processor", 85),
        ("electric kettle", 32),
        ("10-piece cookware set", 150),
        ("12-piece dinnerware set", 70),
        ("set of 6 wine glasses", 25),
        ("silicone spatula set", 12),
    ],
    "books": [
        ("hardcover mystery novel", 24),
        ("paperback thriller", 12),
        ("illustrated cookbook", 28),
        ("university textbook", 85),
        ("biography of a world leader", 22),
        ("self-help guide", 16),
        ("children's picture book", 10),
        ("graphic novel", 18),
        ("poetry collection", 14),
        ("travel guide", 20),
    ],
}

# Modifiers: text fragment -> multiplicative effect on price
POSITIVE_MODIFIERS = [
    ("premium", 1.35),
    ("professional-grade", 1.4),
    ("high-end", 1.3),
    ("brand new", 1.1),
    ("limited edition", 1.25),
    ("with extended warranty", 1.15),
    ("noise-cancelling", 1.2),
    ("heavy-duty", 1.2),
    ("designer", 1.3),
    ("smart", 1.15),
]

NEGATIVE_MODIFIERS = [
    ("budget", 0.7),
    ("refurbished", 0.65),
    ("entry-level", 0.75),
    ("used, good condition", 0.55),
    ("compact", 0.85),
    ("basic", 0.8),
    ("open-box", 0.75),
    ("second-hand", 0.6),
]

NEUTRAL_FEATURE_PHRASES = [
    "in matte black finish",
    "with fast shipping",
    "includes accessories",
    "for home or office use",
    "with 1-year manufacturer warranty",
    "in excellent condition",
    "with charging cable included",
    "ideal for everyday use",
    "with sleek modern design",
    "backed by great reviews",
]

BRAND_ADJECTIVES = [
    "TopTech", "HomeCraft", "UrbanNest", "KitchenPro", "ReadWell",
    "NovaGear", "ComfortLine", "PrimeChoice", "EliteWorks", "DailyEssentials",
]


def make_description(item_name: str, modifier_phrase: str | None, brand: str) -> str:
    feature = random.choice(NEUTRAL_FEATURE_PHRASES)
    if modifier_phrase:
        return f"{brand} {modifier_phrase} {item_name} {feature}."
    return f"{brand} {item_name} {feature}."


def generate_dataset(n_rows: int = N_ROWS, seed: int = RANDOM_SEED) -> pd.DataFrame:
    random.seed(seed)
    categories = list(ITEM_BANK.keys())
    rows = []

    for i in range(n_rows):
        category = categories[i % len(categories)]
        item_name, base_price = random.choice(ITEM_BANK[category])
        brand = random.choice(BRAND_ADJECTIVES)

        roll = random.random()
        if roll < 0.35:
            modifier_phrase, mult = random.choice(POSITIVE_MODIFIERS)
        elif roll < 0.65:
            modifier_phrase, mult = random.choice(NEGATIVE_MODIFIERS)
        else:
            modifier_phrase, mult = None, 1.0

        description = make_description(item_name, modifier_phrase, brand)

        # Gaussian relative noise (+/- ~12% typical) to mimic real-world
        # pricing variance (seller, condition subtleties, sales, etc.)
        noise = random.gauss(1.0, 0.12)
        price = max(3.0, base_price * mult * noise)
        price = round(price, 2)

        rows.append(
            {
                "id": i + 1,
                "category": category,
                "description": description,
                "price": price,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["id"] = range(1, len(df) + 1)
    return df


def main():
    df = generate_dataset()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(df)} rows to {OUT_PATH}")
    print(df.head())
    print("\nPrice summary by category:")
    print(df.groupby("category")["price"].describe()[["count", "mean", "min", "max"]])


if __name__ == "__main__":
    main()
