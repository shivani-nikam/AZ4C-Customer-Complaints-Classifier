# TiffinRocket Customer Complaints Classifier

## Project Overview

TiffinRocket is a food delivery company that receives thousands of customer reviews. Reading every review manually makes it difficult for the operations team to identify recurring problems.

This project builds a machine-learning system that automatically classifies customer reviews by:

1. **Theme:** Identifies what the customer is complaining about.
2. **Sentiment:** Identifies whether the customer's experience is positive, negative or neutral.
3. **Weekly Report:** Identifies the top three negative complaint themes for a given week, including their counts and example reviews.

The objective is to help the operations team understand recurring customer problems and decide what needs attention.

## Features

### 1. Customer Review Classification

Each review is assigned one theme and one sentiment.

**Supported themes:**

| Theme | Description |
|---|---|
| `late_delivery` | Orders delivered late |
| `cold_food` | Food arriving cold |
| `wrong_item` | Wrong or missing food items |
| `rude_staff` | Rude behaviour by riders, restaurant staff or support staff |
| `price` | Pricing, delivery charges and value for money |
| `app_issue` | App problems, payments, coupons and refunds |
| `other` | Praise, neutral experiences or complaints outside the listed themes |

**Supported sentiments:**

- `positive`
- `negative`
- `neutral`

The classifier returns one theme and sentiment for every input review, maintaining the original input order.

### 2. Weekly Complaint Report

The weekly reporting function:

- Considers a seven-day period starting from the supplied date.
- Counts negative reviews only.
- Excludes the `other` theme.
- Returns up to three themes with the highest complaint counts.
- Sorts equal counts alphabetically by theme.
- Provides one example review for each theme.
- Selects the earliest example by date, using original input order to break date ties.

### 3. Machine Learning Approach

I compared two approaches using the labelled dataset.

**Approach 1: Keyword and Rule-Based Classification**

This approach uses predefined keywords and simple rules to identify complaint themes and sentiments.

**Approach 2: TF-IDF with Logistic Regression**

I selected TF-IDF with class-balanced Logistic Regression.

The implementation uses:
- `TfidfVectorizer` to convert review text into numerical features.
- One Logistic Regression model to predict themes.
- Another Logistic Regression model to predict sentiments.
- `class_weight="balanced"` to account for differences in class frequencies.
- Model caching to avoid training the models repeatedly.

The selected approach performed better than the keyword-based baseline on my held-out test set.

## Dataset

The dataset is generated using the assignment-provided script.

It contains:

- 1,404 customer reviews.
- 600 labelled reviews.
- 804 unlabelled reviews.
- Reviews containing spelling mistakes, Hinglish, emojis and different writing styles.

The 600 labelled reviews were used for supervised training and evaluation.

The unlabelled reviews were not manually labelled. The classifier predicts their theme and sentiment when they are passed to the classification or weekly reporting functions.

The original generated dataset is not committed to GitHub. It can be recreated using the invitation email.

## Research and Evaluation

I used an 80/20 stratified train-test split with `random_state=42`.

- Training data: 480 labelled reviews.
- Testing data: 120 labelled reviews.

Both approaches were evaluated on the same held-out test set.

| Approach | Theme Accuracy | Theme Macro F1 | Sentiment Accuracy | Sentiment Macro F1 |
|---|---:|---:|---:|---:|
| Keyword and Rules | 0.708 | 0.664 | 0.550 | 0.531 |
| TF-IDF + Balanced Logistic Regression | 0.858 | 0.834 | 0.850 | 0.825 |

### Performance and Cost

- Model training time: 0.2461 seconds.
- Rule-based prediction time: 1.0073 seconds per 1,000 reviews.
- Trained model prediction time: 0.0652 seconds per 1,000 reviews, after training.
- Direct external-service cost: $0 per 1,000 reviews.
- Both approaches use local processing and no paid external API.

The model is cached after training, so it does not need to be retrained for every prediction call.

Macro F1 was also included because the dataset contains unequal numbers of examples across classes. It gives each class equal importance when calculating the average F1 score.

These results come from one train-test split. Actual performance may vary on unseen reviews.

For further details, see [RESEARCH.md](RESEARCH.md).

## Project Structure

```text
AZ4C-Customer-Complaints-Classifier/
│
├── data/
│   └── generate.py
│
├── reviews/
│   ├── __init__.py
│   ├── classifier.py
│   └── llm.py
│
├── tests/
│   ├── test_assignment_contract.py
│   └── ...
│
├── .gitignore
├── conftest.py
├── README.md
├── RESEARCH.md
├── requirements.txt
└── run_weekly_reports.py
```

The generated `data/reviews.csv` file is excluded from Git using `.gitignore`.

## Installation and Execution

### Prerequisites

- Python 3.10 or newer
- Git
- A GitHub account

### Step 1: Clone the repository

```bash
git clone https://github.com/shivani-nikam/AZ4C-Customer-Complaints-Classifier.git

cd AZ4C-Customer-Complaints-Classifier
```

### Step 2: Generate the dataset

Use the email address that received the AZ4C invitation.

```bash
python data/generate.py --me YOUR_INVITATION_EMAIL
```

This creates the `data/reviews.csv` file.

### Step 3: Install dependencies

```bash
python -m pip install -r requirements.txt
```

### Step 4: Run automated tests

```bash
python -m pytest -q
```

### Step 5: Generate weekly reports

```bash
python run_weekly_reports.py
```

The script prints the top three negative complaint themes for each week, along with their counts and example reviews.

## Example Output

```text
Week starting: 2026-09-14

- app_issue: 65 complaints
  Example: 3rd time this month. usually good but double payment taken...

- price: 42 complaints
  Example: Txaes and fees doubled my bill...

- cold_food: 35 complaints
  Example: ordered dinner last night. had to microwave everything...
```

The actual output depends on the generated dataset and predictions.

## Testing

I added tests to check the important assignment requirements, including:

- Empty input handling.
- Weekly date filtering.
- Negative sentiment filtering.
- Exclusion of the `other` theme.
- Correct ordering when complaint counts are equal.
- Selection of the earliest example review.
- Classification when labels are missing.
- Preservation of existing labels.
- Avoiding unintended changes to input reviews.

**Latest test result:**

```text
10 passed in 3.28s
```

The tests were also run successfully after cloning the public GitHub repository into a fresh folder and regenerating the dataset.

## Challenges and How I Approached Them

One of the main challenges was handling real-world customer reviews containing spelling mistakes, Hinglish, emojis, short sentences and multiple complaints.

Another challenge was the unequal distribution of theme labels.

I first implemented a keyword-based approach as a baseline. I then compared it with TF-IDF and class-balanced Logistic Regression using the same held-out test set.

The trained model performed better on both theme and sentiment accuracy, so I selected it for the final implementation.

I also added model caching to avoid repeated training and wrote additional tests to verify the weekly reporting requirements.

## Limitations and Future Improvements

The current model can sometimes confuse overlapping themes, mixed complaints and short reviews.

It may also struggle with sarcasm and context because TF-IDF and Logistic Regression rely on learned text patterns rather than deeper language understanding.

With more time, I would:

- Collect and verify more labelled reviews.
- Investigate inconsistencies in the supplied labels.
- Improve Hinglish and sarcasm handling.
- Experiment with n-grams and model parameters.
- Evaluate performance using additional train-test splits.
- Explore more advanced NLP models.

## AI Tools Disclosure

I used ChatGPT as a learning and development assistant to understand machine-learning concepts, discuss classification approaches, draft and debug code, design additional tests and improve documentation.

I generated the dataset, executed the code, evaluated the approaches, checked the test results and reviewed the implementation myself.

The reported evaluation metrics and execution timings come from my notebook experiments.

## Author

**Shivani Nikam**

AZ4C Campus Assignment — Level 2: Customer Complaints

GitHub Repository: [AZ4C Customer Complaints Classifier](https://github.com/shivani-nikam/AZ4C-Customer-Complaints-Classifier)
