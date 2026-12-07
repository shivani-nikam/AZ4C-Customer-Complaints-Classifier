from datetime import date, timedelta
import sys

from reviews import load_reviews, weekly_report


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="cp1252", errors="replace")
    reviews = load_reviews()

    if not reviews:
        print("No reviews found.")
        return

    dates = [date.fromisoformat(row["date"]) for row in reviews]

    first_date = min(dates)
    last_date = max(dates)

    week_start = first_date

    while week_start <= last_date:
        report = weekly_report(reviews, week_start.isoformat())

        print(f"\nWeek starting: {week_start.isoformat()}")

        if not report:
            print("No negative themes found.")
        else:
            for item in report:
                print(f"- {item['theme']}: {item['count']} complaints")
                print(f"  Example: {item['example']}")

        week_start += timedelta(days=7)


if __name__ == "__main__":
    main()
