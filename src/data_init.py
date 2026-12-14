from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd
import yfinance as yf
import numpy as np
from sklearn.metrics import r2_score
from datetime import date

TICKER = 'MSTR'
START_DATE = '2024-10-28'
END_DATE = str(date.today())
FORECAST_HORIZONS = (1, 5, 10)
LOOKBACK = 5
MOVE_THRESHOLD = 0.005
TRAINING_SESSIONS = 750
VALIDATION_SESSIONS = 250
TEST_SESSIONS = 250
FEATURE_SETS = ('Without indicators', 'With indicators')
INDICATOR_COLUMNS = (
    'Distance From High', 'Distance From Low', 'SMA20', 'SMA50', 'bb_position', 'bb_width',
    'normalized ATR', 'Daily Change', 'Volatility', 'rvol', 'rsi', 'EMA12', 'EMA26', 'MACD',
    'Signal Line', 'macd hist', 'one_day_window', 'one_week_window', 'one_month_window',
    'three_month_window', 'six_month_window', 'one_year_window',
)


def load_prices(ticker: str = TICKER, start_date: str = START_DATE, end_date: str = END_DATE) -> pd.DataFrame:
    """Load the raw trading history without computing technical indicators."""
    prices = yf.Ticker(ticker=ticker).history(start=start_date, end=end_date)
    if prices.empty:
        raise ValueError(f'No price history returned for {ticker} from {start_date} to {end_date}.')
    return prices


def initialize_df(ticker: str = TICKER, start_date: str = START_DATE, end_date: str = END_DATE) -> pd.DataFrame:
    """Compute indicators with enough prehistory for the 252-session windows."""
    warmup_start = (pd.Timestamp(start_date) - pd.DateOffset(months=13)).date().isoformat()
    df = load_prices(ticker, warmup_start, end_date).copy()

    # all these calculations are from https://github.com/srjdat/finance-trader
    # some of the calculations have been removed or changed to be percent based from the Close price
    df['52wkHigh'] = df.High.rolling(window=252).max()
    df['52wkLow'] = df.Low.rolling(window=252).min()
    df['Distance From High'] = (df.Close - df['52wkHigh']) / df['52wkHigh'] * 100
    df['Distance From Low'] = (df.Close - df['52wkLow']) / df['52wkLow'] * 100

    # moving average
    df['SMA20'] = df.Close / df.Close.rolling(window=20).mean() - 1
    df["SMA50"] = df.Close / df.Close.rolling(window=50).mean() - 1

    # bollinger bands
    df['Upper Band'] = 2 * df.Close.rolling(window=20).std() + df.Close.rolling(window=20).mean()
    df['Lower Band'] = df.Close.rolling(window=20).mean() - 2 * df.Close.rolling(window=20).std()

    # positions 
    df['bb_position'] = (df['Close'] - df['Lower Band']) / (df['Upper Band'] - df['Lower Band'])
    df['bb_width'] = (df['Upper Band'] - df['Lower Band']) / df.Close.rolling(window=20).mean()

    # average true range
    # tr = max(high, close_prev) - min(low, close_prev)
    close_prev = df['Close'].shift(1)
    tr1 = pd.concat([df['High'], close_prev], axis=1).max(axis=1)
    tr2 = pd.concat([df['Low'], close_prev], axis=1).min(axis=1)
    true_range = tr1 - tr2

    n = 14
    atr_values = [np.nan] * len(true_range)
    if len(true_range) >= n:
        atr_values[n - 1] = true_range.iloc[:n].mean()
        for i in range(n, len(true_range)):
            atr_values[i] = (atr_values[i - 1] * (n - 1) + true_range.iloc[i]) / n

    df['ATR'] = pd.Series(data=atr_values, index=true_range.index) # add it into df
    df['normalized ATR'] = df['ATR'] / df['Close']

    # find the volatility
    df["Daily Change"] = df["Close"].pct_change()
    df["Volatility"] = 100 * (df["Daily Change"].rolling(window=20).std())

    # RVOL
    # find sma 10 for volume
    df['Volume SMA 20'] = df['Volume'].rolling(window=20).mean()
    df['rvol'] = df.Volume/df['Volume SMA 20'].shift(1)

    # find rsi
    daily_change = df["Close"].diff()  # today - yesterday

    # change up and down
    change_up, change_down = daily_change.copy(), daily_change.copy()
    change_up[change_up < 0] = 0  # up = close_now - close_prev down = 0
    change_down[change_down > 0] = 0  # up = 0 down = close_prev - close_now

    # average up and down
    average_up = change_up.rolling(14).mean()  # get average for up
    average_down = change_down.rolling(14).mean().abs() #  get average for down # type: ignore
    df['rsi'] = 100 * average_up / (average_up + average_down)

    # MACD
    # ema
    df["EMA12"] = df.Close.ewm(span=12).mean()
    df["EMA26"] = df.Close.ewm(span=26).mean()
    df["MACD"] = (df["EMA12"] - df["EMA26"]) 
    df["Signal Line"] = df["MACD"].ewm(span=9).mean() 
    df["macd hist"] = (df["MACD"] - df["Signal Line"]) 

    # normalize all these 
    df["EMA12"] = df.Close / df['EMA12'] - 1
    df["EMA26"] = df.Close / df['EMA26'] - 1
    df["MACD"] = df['MACD'] / df.Close
    df["Signal Line"] = df['Signal Line'] / df.Close
    df["macd hist"] = (df['macd hist']) / df.Close

    # returns over windows
    df['one_day_window'] = (df['Close'] - df['Close'].shift(1)) / df['Close'].shift(1) * 100
    df['one_week_window'] = (df['Close'] - df['Close'].shift(5)) / df['Close'].shift(5) * 100
    df['one_month_window'] = (df['Close'] - df['Close'].shift(21)) / df['Close'].shift(21) * 100
    df['three_month_window'] = (df['Close'] - df['Close'].shift(63)) / df['Close'].shift(63) * 100
    df['six_month_window'] = (df['Close'] - df['Close'].shift(125)) / df['Close'].shift(125) * 100
    df['one_year_window'] = (df['Close'] - df['Close'].shift(252)) / df['Close'].shift(252) * 100

    return df.loc[start_date:]

def walk_forward(
    rows: int, step_size: int, train_size: int, test_size: int, *, include_partial: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    last_start = rows - (1 if include_partial else test_size)
    return [
        (np.arange(test_start), np.arange(test_start, min(test_start + test_size, rows)))
        for test_start in range(train_size, last_start + 1, step_size)
    ]


def _direction_labels(returns: pd.Series, threshold: float) -> pd.Series:
    return pd.Series(
        np.select([returns > threshold, returns < -threshold], [1, 0], np.nan),
        index=returns.index,
    )

def label(df: pd.DataFrame, horizon: int, threshold: float) -> pd.DataFrame:

    new_df = df.copy()
    new_df['Close Tomorrow'] = new_df['Close'].shift(-horizon)

    # 1 if close tomorrow - close / close > threshold else 0 if close tomorrow - close / close < -threshold
    new_df['Difference'] = (new_df['Close Tomorrow'] - new_df['Close']) / new_df['Close']
    new_df['Label'] = _direction_labels(new_df['Difference'], threshold)

    new_df = new_df.dropna(subset=['Label'])
    new_df['Label'] = new_df['Label'].astype(int) # convert it to int after dropping nans because nans to int conversion throws runtime error
    return new_df

def init(ade: bool = False) -> pd.DataFrame | tuple[pd.Series, pd.DataFrame]:
    if ade:
        return load_experiment_prices()[['Close']]
    df = label(initialize_df(), horizon=5, threshold=MOVE_THRESHOLD)
    return df['Label'], df[['Volume', *INDICATOR_COLUMNS]]


def _trading_windows(features: pd.DataFrame) -> np.ndarray:
    # Build windows before filtering labels, so every window is consecutive trading rows.
    lagged = pd.concat([features.shift(lag) for lag in range(LOOKBACK - 1, -1, -1)], axis=1)
    return lagged.to_numpy(dtype=np.float32).reshape(len(features), LOOKBACK, len(features.columns))


def load_experiment_prices(*, with_indicators: bool = False) -> pd.DataFrame:
    start_date = (pd.Timestamp(END_DATE) - pd.DateOffset(years=6)).date().isoformat()
    load = initialize_df if with_indicators else load_prices
    return load(TICKER, start_date, END_DATE)


def split_target_rows(rows: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reserve the latest complete train, validation and test periods before filtering labels."""
    required = TRAINING_SESSIONS + VALIDATION_SESSIONS + TEST_SESSIONS
    if rows < required:
        raise ValueError(f'The experiment needs {required} trading days. Only {rows} are available.')
    training_start = rows - required
    validation_start = training_start + TRAINING_SESSIONS
    test_start = validation_start + VALIDATION_SESSIONS
    return (
        np.arange(training_start, validation_start),
        np.arange(validation_start, test_start),
        np.arange(test_start, rows),
    )


@dataclass(frozen=True)
class DirectionPredictions:
    test: np.ndarray
    label: str


PredictUp = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], DirectionPredictions]


def print_test_errors(close: pd.Series, estimates: pd.DataFrame, horizon: int) -> None:
    actual = close.reindex(estimates.index)
    origin = close.shift(horizon).reindex(estimates.index)
    realized_return = (actual - origin) / origin
    large_move = np.isfinite(realized_return) & (realized_return.abs() > MOVE_THRESHOLD)
    rows = {}
    for name, predicted in estimates.items():
        valid = np.isfinite(actual) & np.isfinite(predicted)
        error = (predicted - actual)[valid]
        moves = large_move & valid
        direction_correct = np.sign((predicted - origin)[moves]) == np.sign(realized_return[moves])
        rows[name] = {
            'Test days': len(error),
            'MAE ($)': error.abs().mean(),
            'RMSE ($)': np.sqrt(error.pow(2).mean()),
            'R²': r2_score(actual[valid], predicted[valid]) if len(error) >= 2 else np.nan,
            'Mean signed error ($)': error.mean(),
            'Move days': int(moves.sum()),
            'Move MAE ($)': (predicted - actual)[moves].abs().mean(),
            'Move direction (%)': 100 * direction_correct.mean(),
        }
    print(f'\n{horizon}-trading-day forecasts on {estimates.index[0]:%Y-%m-%d} through {estimates.index[-1]:%Y-%m-%d}')
    print(f'Move metrics use absolute realized changes above {MOVE_THRESHOLD:.1%}.')
    print(pd.DataFrame.from_dict(rows, orient='index').to_string(float_format=lambda value: f'{value:.3f}'))


def forecast_prices(predictors: tuple[PredictUp, ...], *, report: bool = True) -> dict[int, pd.DataFrame]:
    """Fit on training labels, tune on validation labels, and forecast prices on held-out dates."""
    prices = load_experiment_prices(with_indicators=True)
    close = prices['Close']
    train_targets, validation_targets, test_targets = split_target_rows(len(close))
    close_windows = _trading_windows(prices[['Close']])
    indicator_windows = _trading_windows(prices[['Close', *INDICATOR_COLUMNS]])
    windows = dict(zip(FEATURE_SETS, (close_windows, indicator_windows)))
    valid_windows = np.isfinite(indicator_windows).all(axis=(1, 2))
    test_forecasts = {}

    for horizon in FORECAST_HORIZONS:
        future_close = close.shift(-horizon)
        returns = (future_close - close) / close
        labels = _direction_labels(returns, MOVE_THRESHOLD).to_numpy()
        valid_origins = valid_windows & (np.isfinite(returns) & (close > 0) & (future_close > 0)).to_numpy() # pyright: ignore[reportAttributeAccessIssue]
        returns = returns.to_numpy()

        # Purge outcomes that arrive after the first forecast origin in the next period.
        train = train_targets[train_targets <= validation_targets[0] - horizon] - horizon
        train = train[train >= 0]
        train = train[valid_origins[train] & np.isfinite(labels[train])]
        validation = validation_targets[validation_targets <= test_targets[0] - horizon] - horizon
        validation = validation[valid_origins[validation]]
        test = test_targets - horizon
        test = test[valid_origins[test]]

        train_labels = labels[train].astype(int)
        validation_labels = labels[validation]
        if np.unique(train_labels).size != 2 or not np.isfinite(validation_labels).any() or not len(test):
            raise ValueError(f'Insufficient usable training, validation or test data for the {horizon}-day horizon.')

        up_return = returns[train[train_labels == 1]].mean()
        down_return = returns[train[train_labels == 0]].mean()
        test_prices = close.iloc[test_targets].to_frame('Actual Close')
        for feature_set, features in windows.items():
            for predict_up in predictors:
                result = predict_up(features[train], train_labels, features[validation], validation_labels, features[test])
                test_prices[f'{result.label} ({feature_set})'] = _price_estimates(
                    close, test, horizon, result.test, up_return, down_return
                )

        if report:
            print_test_errors(close, test_prices.drop(columns='Actual Close'), horizon)
        test_forecasts[horizon] = test_prices

    return test_forecasts


def _price_estimates(close, origins, horizon, up_probability, up_return, down_return) -> pd.Series:
    expected_return = down_return + up_probability * (up_return - down_return)
    values = close.iloc[origins].to_numpy() * (1 + expected_return)
    return pd.Series(values, index=close.index[origins + horizon])
