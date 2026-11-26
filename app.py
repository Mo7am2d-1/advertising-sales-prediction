"""Streamlit app: advertising sales prediction.

Trains a random forest on the ISLR Advertising dataset (included in this
repo) and lets you try different TV / radio / newspaper budgets to see the
predicted sales.

Run with:  streamlit run app.py
"""

import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.metrics import r2_score, mean_squared_error


@st.cache_data
def load_data():
    return pd.read_csv("Advertising.csv", index_col=0)


@st.cache_resource
def train_models(df):
    X = df[["TV", "Radio", "Newspaper"]]
    y = df["Sales"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42)
    rf = RandomForestRegressor(n_estimators=200, random_state=42).fit(X_train, y_train)
    lr = LinearRegression().fit(X_train, y_train)
    stats = {}
    for name, m in [("Random Forest", rf), ("Linear Regression", lr)]:
        pred = m.predict(X_test)
        stats[name] = {
            "r2": r2_score(y_test, pred),
            "rmse": mean_squared_error(y_test, pred) ** 0.5,
            "cv_r2": cross_val_score(m, X, y, cv=KFold(5, shuffle=True, random_state=42), scoring="r2").mean(),
        }
    return rf, stats, X_test, y_test


df = load_data()
rf, stats, X_test, y_test = train_models(df)

st.title("Advertising sales prediction")
st.write("Predict product sales (thousands of units) from advertising "
         "budgets (thousands of dollars). Dataset: ISLR Advertising, "
         f"{len(df)} markets.")

st.subheader("Model comparison")
st.dataframe(pd.DataFrame(stats).T.rename(columns={
    "r2": "Test R2", "rmse": "Test RMSE", "cv_r2": "5-fold CV R2"}))

st.sidebar.header("Set ad budgets")
tv = st.sidebar.slider("TV", 0.0, 300.0, 150.0, 1.0)
radio = st.sidebar.slider("Radio", 0.0, 50.0, 25.0, 0.5)
news = st.sidebar.slider("Newspaper", 0.0, 115.0, 25.0, 0.5)

pred = rf.predict(pd.DataFrame([{"TV": tv, "Radio": radio, "Newspaper": news}]))[0]
st.subheader(f"Predicted sales: {pred:.1f} thousand units")

st.subheader("Model fit on held-out test data")
chart = pd.DataFrame({"actual": y_test.values, "predicted": rf.predict(X_test)})
st.scatter_chart(chart, x="actual", y="predicted")

with st.expander("Dataset"):
    st.dataframe(df)
