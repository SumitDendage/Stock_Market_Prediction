# Stock Market Price Prediction

Time-series experiments for forecasting stock closing prices: an **LSTM network** trained on 60-day windows of Google (GOOG) prices, and baseline **linear regression** and LSTM studies on Tesla and Google datasets with interactive Plotly charts.

<!-- live:start -->
[![Live demo](https://img.shields.io/badge/Live%20demo-sumitdendage--projects.netlify.app%2Fstock--market--prediction-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://sumitdendage-projects.netlify.app/stock-market-prediction/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live demo: [sumitdendage-projects.netlify.app/stock-market-prediction](https://sumitdendage-projects.netlify.app/stock-market-prediction/)**

[![Screenshot of the live site](docs/screenshot.jpg)](https://sumitdendage-projects.netlify.app/stock-market-prediction/)
<!-- live:end -->

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras%20LSTM-FF6F00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-interactive%20charts-3F4F75?logo=plotly&logoColor=white)

## Notebooks

### `stock__pred_.ipynb` — LSTM forecaster (main model)

1. Download daily GOOG prices for 2015–2023 with **yfinance** (any ticker works).
2. Scale closing prices to 0–1 with `MinMaxScaler`.
3. Build sliding windows: the previous **60 days** predict the next day's close.
4. Split chronologically, 80 % train / 20 % test (no shuffling, so the test set is truly "future").
5. Stacked **LSTM (50 units) → Dropout → LSTM → Dropout → Dense** network, trained for 20 epochs.
6. Inverse-scale predictions, plot them against real prices and report the test MSE.
7. Moving-average visualisations of the price series.

### `stock_pdt.ipynb` — exploration and baselines

- Tesla daily prices (June 2010 – March 2019): summary statistics and an interactive Plotly price chart.
- **Linear regression on time** as a trend baseline: R² 0.866 (train) / 0.861 (test).
- Further LSTM experiments on a Google price dataset.

## Run it

```bash
git clone https://github.com/SumitDendage/Stock_Market_Prediction.git
cd Stock_Market_Prediction
pip install numpy pandas matplotlib scikit-learn tensorflow yfinance plotly chart-studio jupyter
jupyter notebook stock__pred_.ipynb
```

The notebooks were written in Google Colab; `stock_pdt.ipynb` expects `tesla.csv` and `Google_train_data.csv` (Kaggle price histories) in the working folder.

## Notes

Next-day price models look accurate on charts because tomorrow's price is close to today's. A fair evaluation compares against a naive "tomorrow = today" baseline and reports directional accuracy — good next steps for this project. This is a learning project, not trading advice.

## Deployment

Live at https://sumitdendage-projects.netlify.app/stock-market-prediction/, hosted on Netlify together with my other project demos.

The site is static files in [`docs/`](docs/) with no build step, so any static host can serve it: `netlify.toml` already points Netlify at `docs/`, and GitHub Pages works with *Settings → Pages → Deploy from a branch → `main` / `/docs`*.

## Author

**Sumit Dendage** · [GitHub](https://github.com/SumitDendage) · [LinkedIn](https://www.linkedin.com/in/sumit-dendage-636a50201) · [Medium](https://dendagesumitbalkrishna123.medium.com)
