# Advanced Time Series Forecasting with Neural Prophet and Model Explainability

## Project Overview

This project implements an **advanced multivariate time series forecasting system** using **Neural Prophet**, with a strong emphasis on **model interpretability**. The goal is not only to achieve accurate forecasts, but also to **explain *why* the model makes specific predictions**, which is a critical requirement for real-world data science and business decision-making.

The project is designed to meet the requirements of **Cocilent’s Advanced Time Series Forecasting assignment**, demonstrating end-to-end ownership of the data pipeline, feature engineering, model training, evaluation, and explainability.

---

## Key Objectives

* Build a **multivariate Neural Prophet forecasting model**
* Handle **seasonality, holidays, and regime shifts**
* Perform **feature engineering** with domain-driven regressors
* Apply **model explainability techniques (SHAP)**
* Provide a **clear interpretation** linking predictions to domain knowledge

---

## Dataset Description

* **Source**: Stock market data via `yfinance`
* **Asset Used**: Apple Inc. (AAPL)
* **Time Period**: 2015 – 2024
* **Frequency**: Business days

### Target Variable

* `y`: Closing stock price

### External Regressors

* `Volume`: Trading volume (market participation)
* `hl_spread`: High–Low price spread (volatility proxy)
* `returns`: Daily percentage returns (momentum indicator)

This dataset naturally exhibits:

* Strong **weekly and yearly seasonality**
* **Market regime shifts** (bull/bear markets, COVID crash)
* High volatility and non-linear dynamics

---

## Data Pipeline

The project follows a fully autonomous data pipeline:

1. Data acquisition using `yfinance`
2. Data cleaning and missing value handling
3. Feature engineering based on financial domain knowledge
4. Scaling of external regressors
5. Train–test split based on time
6. Forecast generation and evaluation

---

## Model Architecture: Neural Prophet

### Core Configuration

* Lagged observations (`n_lags = 30`)
* One-step-ahead forecasting
* Additive trend and seasonality

### Seasonality Components

* Weekly seasonality (trading-week effects)
* Yearly seasonality (annual market cycles)

### Holidays

* US market holidays are incorporated to model calendar effects such as reduced trading activity.

### External Regressors

The model integrates future regressors to improve interpretability and accuracy:

* Trading volume
* Volatility proxy (high–low spread)
* Returns (momentum)

---

## Model Training and Evaluation

### Evaluation Metrics

* **MAE (Mean Absolute Error)**
* **RMSE (Root Mean Squared Error)**

These metrics are computed on a **strict time-based test set**, ensuring no data leakage.

### Visual Analysis

* Forecast vs actual values
* Trend, seasonality, and regressor component plots

---

## Model Explainability

### Why Explainability?

In real-world applications, stakeholders need to understand **why a forecast was made**, not just the numerical accuracy. Neural Prophet itself is not directly compatible with SHAP, so an industry-standard workaround is used.

### SHAP via Surrogate Model

* A **Random Forest regressor** is trained as a surrogate model
* SHAP (SHapley Additive exPlanations) is applied to:

  * Quantify feature importance
  * Understand directional impact of features
  * Analyze nonlinear interactions

### Explainability Outputs

* SHAP summary plots
* SHAP dependence plots for each regressor

---

## Interpretation of Results (Why the Model Predicts What It Does)

### Feature-Level Insights

* **Volume**: High importance during earnings periods and volatile market phases, indicating strong market participation effects
* **High–Low Spread**: Dominant during regime shifts, capturing volatility-driven price movements
* **Returns**: Reflects short-term momentum and mean-reversion behavior

### Temporal Components

* **Trend**: Governs long-term price direction
* **Weekly Seasonality**: Reflects trading-week structure
* **Yearly Seasonality**: Captures fiscal and macroeconomic cycles
* **Holidays**: Explain flat or irregular forecasts during non-trading days

### Final Explanation

Each forecast is the result of:

* A long-term trend component
* Adjustments from external regressors
* Repeating seasonal patterns
* Calendar-driven holiday effects

This creates a transparent link between **model predictions and financial domain knowledge**.

---

## Tools and Libraries Used

* Python
* NeuralProphet
* yfinance
* Scikit-learn
* SHAP
* Matplotlib
* NumPy & Pandas

---

## Skills Demonstrated

* Advanced time series forecasting
* Multivariate modeling
* Feature engineering
* Hyperparameter control
* Explainable AI (XAI)
* Domain-aware interpretation

---

## Conclusion

This project demonstrates a **production-ready, interpretable forecasting pipeline** using Neural Prophet. By combining strong predictive performance with explainability, it reflects the level of understanding expected for **advanced data science and machine learning roles**.

---

*End of README*
