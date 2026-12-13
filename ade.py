import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf
from data_init import FORECAST_HORIZONS, init, print_test_errors, split_target_rows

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

def ade(*, show: bool = True):
    df: pd.DataFrame = init(ade = True) # type: ignore
    # window size for ade got from: Cui, T., Xu, G., Zhou, A., Chen, J., Cook, A., & Wang, Z. (2026). APSO-enhanced algebraic derivative estimation approach for real-time traffic flow prediction on critical road sections during wildfire evacuation. Transportmetrica B: Transport Dynamics, 14(1). https://doi.org/10.1080/21680566.2025.2612243
    N_ADE = [25, 50, 100]
    _, _, test_targets = split_target_rows(len(df))
    test_dates = df.index[test_targets]
    close = df['Close']

    for delta in FORECAST_HORIZONS:
        estimates = {}
        for window in N_ADE:
            ade_preds = [ade_forecast(close, target - delta, window, delta) for target in test_targets]
            prediction_column = f'ade_pred_{delta}_{window}'
            error_column = f'ade_error_{delta}_{window}'
            forecast = pd.Series(ade_preds, index=test_dates, dtype=float)
            df[prediction_column] = forecast
            df[error_column] = df[prediction_column] - close
            estimates[f'N_ADE={window}'] = forecast
        print_test_errors(close, pd.DataFrame(estimates), delta)

    df_plot = df.iloc[test_targets]

    fig, axes = plt.subplots(
        len(FORECAST_HORIZONS), 1, figsize=(12, 9), sharex=True, sharey=True,
        squeeze=False, layout='constrained',
    )
    axes = axes[:, 0]
    fig.suptitle('ADE forecasts on the shared test period')

    for delta, ax in zip(FORECAST_HORIZONS, axes):
        ax.plot(df_plot.index, df_plot['Close'], label='Actual Close', color='black', alpha=.7)
        for window in N_ADE:
            ax.plot(df_plot.index, df_plot[f'ade_pred_{delta}_{window}'], label=f'N_ADE={window}', linewidth=1)
        ax.set_title(f'{delta}-trading-day horizon')
        ax.set_ylabel('Closing price ($)')
        ax.grid(alpha=.25)

    axes[-1].set_xlabel('Target date')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))
    if show:
        plt.show()
    return df


def main():
    ade()

if __name__ == "__main__":
    main()
