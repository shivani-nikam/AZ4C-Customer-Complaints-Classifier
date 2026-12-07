# Research note — Level 2: Customer Complaints

## 1. What I compared

I used 600 labelled reviews, with 480 for training and 120 for testing.
I used an 80/20 stratified split with random_state=42. Both approaches
were evaluated on the same test set.

| Approach | Theme accuracy | Theme macro F1 | Sentiment accuracy | Sentiment macro F1 | Time per 1,000 reviews |
|---|---:|---:|---:|---:|---:|
| Keyword and rules | 0.708 | 0.664 | 0.550 | 0.531 | 1.0073 seconds |
| TF-IDF + balanced Logistic Regression | 0.858 | 0.834 | 0.850 | 0.825 | 0.0652 seconds |

The trained model took 0.2461 seconds to train locally. Its prediction
time was measured after training. Both approaches used local processing
with no paid external API.

The trained approach uses TF-IDF and two class-balanced Logistic
Regression models: one for theme and one for sentiment.

## 2. Labels

The dataset contained 1,404 reviews: 600 labelled and 804 unlabelled.
I used the 600 labelled reviews for supervised training and evaluation.
I did not manually label the unlabelled reviews. The classifier predicts
their labels when they are passed to classify or weekly_report.

Some supplied labels may contain errors. For example, a review about
cold biryani with negative emojis was labelled rude_staff and neutral.
The model predicted cold_food and negative. This disagreement may
reflect annotation noise, but it does not prove which label is correct.

## 3. What I chose and why

I chose TF-IDF with class-balanced Logistic Regression because it
performed better than the keyword baseline on both theme and sentiment
accuracy and macro F1. It also processed 1,000 reviews faster in my
local benchmark after the one-time training step.

## 4. Where it goes wrong

The model can confuse themes when a review contains multiple details.
For example, "hostel order. got veg instead of chicken..." was labelled
wrong_item but predicted as rude_staff.

It can also make sentiment mistakes. "yummy dal makhani" was labelled
positive but predicted as negative. A review about great taste and an
estimated 25-minute wait was labelled neutral but predicted as negative.

These examples show that the model can struggle with mixed sentiment,
short reviews and overlapping themes. The supplied labels may themselves
contain noise.

## 5. One number that shows it works

The selected model achieved 0.858 theme accuracy and 0.850 sentiment
accuracy on 120 held-out reviews that were not used for training.

These results come from one train/test split, so performance may vary
on different reviews.
