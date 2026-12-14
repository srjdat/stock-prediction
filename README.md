# Stock Trend Predictor

This is more research focused instead of a simple passion project. If you have any questions or suggestions please feel free to reach out and let me know. 

This project compares XGBoost, neural networks, and algebraic derivative estimation (ADE) on historical closing prices for user picked stocks (currently using MSTR). Each method forecasts 1, 5, and 10 trading sessions ahead. The machine learning models are evaluated with closing prices alone and with closing prices plus technical indicators.

## Run the experiment

```sh
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

`python main.py` runs ADE, the neural networks, and XGBoost in that order. It prints test metrics for each forecast horizon and opens three figures comparing predicted and actual closing prices. Run `python ade.py`, `python nn.py`, or `python trees.py` to inspect one method on its own.

## Performance times

Run `python benchmark.py` and copy the three averages into the table. The benchmark runs each method five times and reports elapsed seconds. Each run includes its Yahoo Finance data download, any feature computation and model training, and forecast generation. The benchmark skips test metric tables and plots.


----------------------------------------------------------------------------------------------
| ADE   | Linear and quadratic forecasts with window parameters of 25, 50, and 100  | .244s  |
| NN    | MLP and LSTM, each with both feature sets                                 | .297s  |
| Trees | XGBoost with depth limits of 30, 50, and 100, each with both feature sets | 1.131s |
----------------------------------------------------------------------------------------------


## How the experiment works

1. **Load trading history.** The experiment requests six years of user picked stock history ending November 21, 2026. Runs with indicators fetch 13 additional months of earlier data so the longest rolling calculations have enough history. The 22 indicators cover distance from 52-week highs and lows, moving averages, Bollinger Bands, range and volatility, relative volume, RSI, MACD, and trailing returns.
2. **Set aside test dates.** The data pipeline reserves the latest 750 training, 250 validation, and 250 test sessions in chronological order before filtering labels. For each horizon, it maps target dates back to their forecast dates and drops training and validation outcomes that would arrive after the next period's first forecast date. ADE uses the same test-period rule and computes its forecast from the rolling price history at each forecast date.
3. **Train the direction models.** The neural networks and trees receive five consecutive trading sessions of features, ending at the forecast date. The training labels are up for a forward return above +0.5% and down for a return below −0.5%. Moves of 0.5% or less in either direction are excluded from directional training and can still receive test forecasts. The neural networks use validation loss to select their weights. XGBoost fits each of the three configured depths on the training set.
4. **Estimate the closing price.** For the neural networks and trees, the predicted probability of an up move weights the average up and down returns observed in training. The resulting return is applied to the close on the forecast date. Linear ADE projects that close using an estimated slope. The quadratic method projects a fitted level, slope, and curvature from a trailing window. All forecasts are aligned with the date of the close they predict.
5. **Score the test forecasts.** The console reports the number of scored days, MAE, RMSE, R², and mean signed error. It also reports the number of move days, move-day MAE, and direction accuracy on days when the realized move from the forecast date exceeds 0.5% in absolute value.

## Repository files

| File | What it does |
| --- | --- |
| [README.md](README.md) | Documents setup, experiment design, runtime results, and research references. |
| [main.py](main.py) | Sets thread-related environment variables, runs all three experiments, and displays the plots together. |
| [benchmark.py](benchmark.py) | Runs each forecast method five times and prints its average elapsed time in seconds. |
| [data_init.py](data_init.py) | Holds the ticker, dates, horizons, lookback, and split sizes. Downloads prices with `yfinance`, calculates indicators, builds training and test samples, converts direction probabilities to prices, and prints shared metrics. It also contains standalone `label` and `walk_forward` helpers. |
| [ade.py](ade.py) | Implements the printed linear ADE formula and a quadratic trend estimate using trapezoidal weighting. Evaluates both at window parameters of 25, 50, and 100 and plots their test forecasts. The printed linear formula gives a negative slope on a constant positive price series. |
| [nn.py](nn.py) | Defines PyTorch MLP and LSTM classifiers. The MLP flattens the five-session window and the LSTM reads it in order. Both use training-only feature scaling and validation-based early stopping before producing test probabilities. |
| [trees.py](trees.py) | Flattens each five-session window and trains a 50-estimator XGBoost classifier at each configured depth. It converts the models' up probabilities into test price estimates through the shared pipeline and plots the results. |
| [requirements.txt](requirements.txt) | Lists the packages for data retrieval, feature processing, model training, and plotting. |
| [.gitignore](.gitignore) | Excludes the local virtual environment, Python bytecode caches, and local scratch scripts `test.py` and `test_ade.py`. |

## Research and source references

- Cui et al. (2026) is the source cited in `ade.py` for Equation (11) and the linear ADE window settings. [APSO-enhanced algebraic derivative estimation approach for real-time traffic flow prediction on critical road sections during wildfire evacuation](https://doi.org/10.1080/21680566.2025.2612243)
- Fliess and Join (2009), sections 3 and 4.1, is the source cited in `ade.py` for the degree-two Taylor model used in the quadratic forecasts. [A mathematical proof of the existence of trends in financial time series](https://arxiv.org/abs/0901.1945)
- `data_init.py` credits the original technical indicator calculations to [finance-trader](https://github.com/srjdat/finance-trader).
