# SpendSense Model Card

## Intended use

SpendSense is an educational personal-finance analytics application for categorising transactions and exploring spending patterns. It is not a bank-connected financial adviser, accounting system, fraud detector, or source of guaranteed forecasts.

## Data

The demo transactions are synthetic. The app accepts user-provided CSV data with required `date`, `description`, and `amount` columns; `category` and `payment_method` are optional. Uploaded data is handled in Streamlit session state. The application does not connect to bank accounts.

Avoid uploading credentials, full account numbers, or transaction data you are not authorized to process. Treat exports and screenshots as potentially sensitive financial information.

## Models and analytical methods

- **Expense categorisation:** TF-IDF text features with a Logistic Regression classifier. The starter training corpus is a small curated keyword dataset, so predictions may be unreliable for unfamiliar merchants, ambiguous descriptions, or multilingual text.
- **Unusual-spend flags:** Isolation Forest identifies observations that differ from the fitted transaction distribution. A flag is a prompt for human review, not evidence of fraud or wrongdoing.
- **Month-end forecast:** Linear Regression provides a simple trend-based baseline. It may not capture seasonality, irregular bills, one-off purchases, or changing behaviour.
- **Recurring payments:** subscription candidates are inferred from repeated merchant/amount patterns and should be checked manually.

## Evaluation and limitations

The README does not establish production-grade validation metrics for these models. Before relying on outputs, evaluate categorisation with a representative labelled holdout set, anomaly flags with reviewed examples and suitable precision/recall measures, and forecasts with time-ordered backtesting against simple baselines. Avoid random train/test splits for time-dependent forecasting.

Demo data is synthetic and cannot establish performance for an individual's real finances. Predictions and anomaly flags can be wrong; users should verify source transactions and calculations.

## Responsible use

Do not treat anomaly flags as fraud verdicts or use automated categories and forecasts as the sole basis for financial decisions. Keep uploaded transaction data private, share exports carefully, and do not commit personal datasets, credentials, or secrets to the repository.

## Reproducibility

Install dependencies and start the app:

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```
