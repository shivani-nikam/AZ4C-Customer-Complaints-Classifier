
"""Theme and sentiment classification for TiffinRocket reviews."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from datetime import date, timedelta

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

THEMES = (
    "late_delivery", "cold_food", "wrong_item",
    "rude_staff", "price", "app_issue", "other"
)

SENTIMENTS = ("positive", "negative", "neutral")

DATA = Path(__file__).resolve().parents[1] / "data" / "reviews.csv"

# Cache the trained models so we train only once.
_MODEL_CACHE = None


def load_reviews(path: str | Path = DATA) -> list[dict]:
    """Load every review from the CSV file."""
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _get_models():
    """Train models using all available labelled reviews."""
    global _MODEL_CACHE

    if _MODEL_CACHE is not None:
        return _MODEL_CACHE

    reviews = load_reviews()

    labelled = [
        row for row in reviews
        if row.get("theme") and row.get("sentiment")
    ]

    if not labelled:
        raise ValueError("No labelled reviews available for training.")

    texts = [
        re.sub(r"\s+", " ", row["text"].lower().strip())
        for row in labelled
    ]

    themes = [row["theme"] for row in labelled]
    sentiments = [row["sentiment"] for row in labelled]

    vectorizer = TfidfVectorizer()
    features = vectorizer.fit_transform(texts)

    theme_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    sentiment_model = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )

    theme_model.fit(features, themes)
    sentiment_model.fit(features, sentiments)

    _MODEL_CACHE = (
        vectorizer,
        theme_model,
        sentiment_model
    )

    return _MODEL_CACHE


def classify(texts: list[str]) -> list[dict]:
    """Predict one theme and sentiment for each input review."""
    if not texts:
        return []

    vectorizer, theme_model, sentiment_model = _get_models()

    cleaned_texts = [
        re.sub(r"\s+", " ", str(text).lower().strip())
        for text in texts
    ]

    features = vectorizer.transform(cleaned_texts)

    predicted_themes = theme_model.predict(features)
    predicted_sentiments = sentiment_model.predict(features)

    return [
        {"theme": str(theme), "sentiment": str(sentiment)}
        for theme, sentiment in zip(
            predicted_themes, predicted_sentiments
        )
    ]


def weekly_report(reviews: list[dict], week_start: str) -> list[dict]:
    """Return the top three negative themes for a seven-day period."""

    start = date.fromisoformat(week_start)
    end = start + timedelta(days=7)

    selected = []

    # Select reviews belonging to the requested week.
    for index, review in enumerate(reviews):
        review_date = date.fromisoformat(review["date"])

        if start <= review_date < end:
            selected.append((index, review_date, dict(review)))

    # Classify reviews if either label is missing.
    missing_positions = [
        position
        for position, (_, _, review) in enumerate(selected)
        if not review.get("theme") or not review.get("sentiment")
    ]

    if missing_positions:
        missing_texts = [
            selected[position][2]["text"]
            for position in missing_positions
        ]

        predictions = classify(missing_texts)

        for position, prediction in zip(
            missing_positions, predictions
        ):
            review = selected[position][2]
            review["theme"] = prediction["theme"]
            review["sentiment"] = prediction["sentiment"]

    # Group only negative reviews, excluding "other".
    grouped = {}

    for index, review_date, review in selected:
        theme = review["theme"]
        sentiment = review["sentiment"]

        if sentiment == "negative" and theme != "other":
            grouped.setdefault(theme, []).append(
                (review_date, index, review["text"])
            )

    # Sort by count descending, then theme alphabetically.
    top_themes = sorted(
        grouped,
        key=lambda theme: (-len(grouped[theme]), theme)
    )[:3]

    report = []

    for theme in top_themes:
        earliest = min(
            grouped[theme],
            key=lambda item: (item[0], item[1])
        )

        report.append({
            "theme": str(theme),
            "count": len(grouped[theme]),
            "example": earliest[2]
        })

    return report
