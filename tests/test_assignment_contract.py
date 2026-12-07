
from reviews import classifier as classifier_module
from reviews.classifier import weekly_report, classify


def make_review(date, text, theme="", sentiment=""):
    return {
        "date": date,
        "text": text,
        "theme": theme,
        "sentiment": sentiment
    }


def test_classify_empty_list():
    assert classify([]) == []


def test_weekly_report_excludes_other_neutral_and_outside_dates():
    reviews = [
        make_review("2026-09-14", "Cold food", "cold_food", "negative"),
        make_review("2026-09-20", "Late delivery", "late_delivery", "negative"),
        make_review("2026-09-15", "Bad taste", "other", "negative"),
        make_review("2026-09-16", "Good price", "price", "neutral"),
        make_review("2026-09-21", "Wrong item", "wrong_item", "negative"),
    ]

    result = weekly_report(reviews, "2026-09-14")

    assert result == [
        {"theme": "cold_food", "count": 1, "example": "Cold food"},
        {"theme": "late_delivery", "count": 1, "example": "Late delivery"},
    ]


def test_ties_are_sorted_alphabetically():
    reviews = [
        make_review("2026-09-14", "Cold one", "cold_food", "negative"),
        make_review("2026-09-15", "Cold two", "cold_food", "negative"),
        make_review("2026-09-14", "Late one", "late_delivery", "negative"),
        make_review("2026-09-15", "Late two", "late_delivery", "negative"),
        make_review("2026-09-14", "Price one", "price", "negative"),
        make_review("2026-09-15", "Price two", "price", "negative"),
    ]

    result = weekly_report(reviews, "2026-09-14")

    assert [item["theme"] for item in result] == [
        "cold_food", "late_delivery", "price"
    ]


def test_example_is_earliest_by_date_then_input_order():
    reviews = [
        make_review("2026-09-15", "Later review", "cold_food", "negative"),
        make_review("2026-09-14", "First same-day review", "cold_food", "negative"),
        make_review("2026-09-14", "Second same-day review", "cold_food", "negative"),
    ]

    result = weekly_report(reviews, "2026-09-14")

    assert result[0]["example"] == "First same-day review"


def test_missing_label_is_classified_without_mutating_input(monkeypatch):
    reviews = [
        make_review("2026-09-14", "Wrong order", "", "negative")
    ]

    def fake_classify(texts):
        assert texts == ["Wrong order"]
        return [{"theme": "wrong_item", "sentiment": "negative"}]

    monkeypatch.setattr(classifier_module, "classify", fake_classify)

    result = weekly_report(reviews, "2026-09-14")

    assert result == [
        {"theme": "wrong_item", "count": 1, "example": "Wrong order"}
    ]

    # Original input should remain unchanged.
    assert reviews[0]["theme"] == ""


def test_fully_labelled_reviews_are_used_as_given(monkeypatch):
    reviews = [
        make_review("2026-09-14", "Customer complaint", "price", "negative")
    ]

    def should_not_be_called(texts):
        raise AssertionError("Classifier should not be called for labelled reviews")

    monkeypatch.setattr(classifier_module, "classify", should_not_be_called)

    result = weekly_report(reviews, "2026-09-14")

    assert result[0]["theme"] == "price"
