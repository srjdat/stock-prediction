import numpy as np
import pandas as pd
from data_init import FORECAST_HORIZONS, init, print_test_errors, split_target_rows

# Window sizes from Cui, T., Xu, G., Zhou, A., Chen, J., Cook, A., & Wang, Z. (2026). APSO-enhanced algebraic derivative estimation approach for real-time traffic flow prediction on critical road sections during wildfire evacuation. Transportmetrica B: Transport Dynamics, 14(1). https://doi.org/10.1080/21680566.2025.2612243
ADE_WINDOWS = (25, 50, 100)


def ade_derivative(y, k, N_ADE) -> float:
    """
        Implement Equation (11) as printed in Cui et al. (2026).

        Equation we are implementing:
        a_1(k) = (6 / N_{ADE}^3) * Σ_{K=1}^{N_{ADE}+1} α_K * (N_{ADE} - 2K) * y[k - K]

        y is a pandas Series, k is the current row, and N_ADE is the
        window parameter for N_ADE + 1 past observations.
        Observations are equally spaced in trading time (sample period 1).

        a_1(k) = (6 / N_ADE**3) * sum(
            alpha_K * (N_ADE - 2*K) * y[k - K]
            for K in range(1, N_ADE + 2)
        )
        alpha_K is 0.5 for K=1 or K=N_ADE+1; otherwise it is 1.
        This uses y[k - 1] through y[k - N_ADE - 1].

        The printed equation is reproduced without an indexing correction.
        For constant prices C, it gives -12*C/N_ADE**2, not zero.
    """

    # user validation
    if N_ADE < 1:
        raise ValueError('N_ADE must be a positive integer.')
    if k < N_ADE + 1:
        return 0.0
    if k >= len(y):
        raise IndexError('The current row is outside the price series.')

    scaling_factor = (6/(N_ADE**3))

    summation: float = 0.0
    for K in range(1, N_ADE + 2):
        alpha_K = .5 if K == 1 or K == N_ADE + 1 else 1
        summation += alpha_K * (N_ADE - 2*K) * y.iloc[k - K]

    a_1k: float = scaling_factor * summation

    return a_1k

def ade_forecast(y, k, N_ADE, delta_k) -> float:
    """
        y = Signal array; DataFrame, Array, etc.
        k = Current time step
        N_ADE = Window size
        delta_k = Steps into the future

        Returns the forecasted value for [k + delta_k] (delta_k number of steps into the future).
    """

    a_1k = ade_derivative(y=y, k=k, N_ADE=N_ADE)
    return y.iloc[k] + a_1k * delta_k


def quadratic_trend(close: pd.Series, window: int) -> pd.DataFrame:
    """
    Estimate the trend, slope and second derivative at each trading day's close.

    Fliess & Join (arXiv:0901.1945v1), sections 3 and 4.1, use a degree-two
    Taylor polynomial. The degree is fixed, while window is the number of
    trading intervals from the oldest close to the forecast origin.
    """
    if window < 2:
        raise ValueError('A quadratic trend requires at least three closes.')

    # At normalized time t = 0 (today), the coefficients of 1, t, t²/2
    # are the level and first two derivatives in units of one window.
    t = np.linspace(-1.0, 0.0, window + 1)
    basis = np.column_stack((np.ones_like(t), t, t**2 / 2))

    # For N=2, the integrals in Eq. (5) reduce to moments of order 0, 1, 2.
    # Apply the same trapezoidal rule to the data and the polynomial so
    # discretization preserves constant, linear and quadratic inputs.
    moments = basis.T.copy()
    moments[:, [0, -1]] *= 0.5
    weights = np.linalg.solve(moments @ basis, moments)
    weights[1] /= window
    weights[2] /= window**2

    result = pd.DataFrame(index=close.index, columns=['trend', 'slope', 'curvature'], dtype=float)
    if len(close) > window:
        history = np.lib.stride_tricks.sliding_window_view(close.to_numpy(dtype=float), window + 1)
        result.iloc[window:] = history @ weights.T
    return result


def quadratic_forecast(trend: pd.DataFrame, horizon: int) -> pd.Series:
    """Extrapolate at the origin, then align the estimate with its target date."""
    estimate = trend['trend'] + horizon * trend['slope'] + 0.5 * horizon**2 * trend['curvature']
    return estimate.shift(horizon)


def ade_forecasts(*, report: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    df: pd.DataFrame = init(ade = True) # type: ignore
    _, _, test_targets = split_target_rows(len(df))
    test_dates = df.index[test_targets]
    close = df['Close']
    trends = {window: quadratic_trend(close, window) for window in ADE_WINDOWS} # type: ignore
    for window, trend in trends.items():
        df[f'ade_curvature_{window}'] = trend['curvature']

    for delta in FORECAST_HORIZONS:
        estimates = {}
        for window in ADE_WINDOWS:
            ade_preds = [ade_forecast(close, target - delta, window, delta) for target in test_targets]
            prediction_column = f'ade_pred_{delta}_{window}'
            error_column = f'ade_error_{delta}_{window}'
            forecast = pd.Series(ade_preds, index=test_dates, dtype=float)
            df[prediction_column] = forecast
            df[error_column] = df[prediction_column] - close
            estimates[f'Linear N_ADE={window}'] = forecast

            curved = quadratic_forecast(trends[window], delta).iloc[test_targets]
            df[f'ade_quadratic_pred_{delta}_{window}'] = curved
            df[f'ade_quadratic_error_{delta}_{window}'] = curved - close.loc[test_dates]
            estimates[f'Quadratic N_ADE={window}'] = curved
        if report:
            print_test_errors(close, pd.DataFrame(estimates), delta) # type: ignore
    return df, test_targets


def ade(*, show: bool = True):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    import matplotlib.pyplot as plt

    df, test_targets = ade_forecasts()
    df_plot = df.iloc[test_targets]

    methods = [('Linear ADE', 'ade_pred'), ('Quadratic trend', 'ade_quadratic_pred')]
    fig, axes = plt.subplots(
        len(FORECAST_HORIZONS), len(methods), figsize=(14, 9), sharex=True, sharey=True,
        squeeze=False, layout='constrained',
    )
    fig.suptitle('ADE forecasts on the shared test period')

    for delta, row in zip(FORECAST_HORIZONS, axes):
        for (method, prefix), ax in zip(methods, row):
            ax.plot(df_plot.index, df_plot['Close'], label='Actual Close', color='black', alpha=.7)
            for window in ADE_WINDOWS:
                ax.plot(df_plot.index, df_plot[f'{prefix}_{delta}_{window}'], label=f'N_ADE={window}', linewidth=1)
            ax.set_title(f'{delta}-trading-day horizon · {method}')
            ax.set_ylabel('Closing price ($)')
            ax.grid(alpha=.25)

    locator = AutoDateLocator(minticks=4, maxticks=6)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    for ax in axes[-1]:
        ax.set_xlabel('Target date')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))
    if show:
        plt.show()
    return df


def main():
    ade()

if __name__ == "__main__":
    main()
