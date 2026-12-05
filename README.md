# SpendSense — AI Financial Behaviour Intelligence

A Streamlit + machine learning personal finance analytics application.

## Features
- Overview dashboard with KPI cards, category charts and spending trends
- CSV transaction import, filters and export
- TF-IDF + Logistic Regression expense categorization
- Isolation Forest unusual-spend detection
- Linear Regression month-end spend forecast
- Recurring subscription detection
- Payment mix, weekday/weekend insights and monthly heatmap

## Run locally
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## CSV schema
Required columns: `date`, `description`, `amount`. Optional: `category`, `payment_method`.

## Deploy
Deploy `app.py` from this repository using https://spendsensemodel.streamlit.app/

## ML caveats
The classifier is a starter model trained on a small curated keyword corpus. Isolation Forest flags are review prompts, not fraud verdicts. Forecasting is a baseline linear trend that requires evaluation against historical data before financial decisions.

Demo transactions are synthetic. Uploaded CSV data is held in Streamlit session state; this app does not connect to banks.
