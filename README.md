# Advertising Sales Prediction

Practice project built with AI assistance on a public dataset. It predicts product
sales from TV, radio and newspaper advertising budgets. It has two parts:

- `sales_prediction.py` - trains linear regression and a random forest,
  compares them on a held-out test split, and plots actual vs predicted.
- `app.py` - a Streamlit web app that shows the model comparison and lets
  you move budget sliders to see the predicted sales.

## Dataset

`Advertising.csv`: the Advertising dataset from the book *An Introduction
to Statistical Learning* (ISLR). 200 markets, with ad budgets for TV,
radio and newspaper (in thousands of dollars) and sales (in thousands of
units). The CSV is included in this repo.

## How to run

```bash
pip install -r requirements.txt
python sales_prediction.py   # model comparison + plots
streamlit run app.py         # web app on http://localhost:8501
```

The script prints R-squared and RMSE for both models on a held-out test
split, saves actual-vs-predicted plots to `results.svg`, and prints the
linear regression coefficients.

## Results (test split = 20%, random_state=42)

| Model             | Test R2 | Test RMSE | 5-fold CV R2     |
|-------------------|---------|-----------|------------------|
| Linear Regression | 0.899   | 1.782     | 0.883 (+/- 0.040)|
| Random Forest     | 0.982   | 0.757     | 0.981 (+/- 0.005)|

(Cross-validation uses shuffled folds.)

The linear coefficients confirm what ISLR shows: TV (+0.045) and radio
(+0.189) budgets are associated with sales, while newspaper (+0.003) adds
almost nothing once the other two are included.

![actual vs predicted](results.svg)

## Honest notes

- Learning exercise on a small textbook dataset, not a production
  forecasting tool.
- The random forest score is helped by the dataset being small and clean.
