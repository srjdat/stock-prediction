from functools import partial

import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from data_init import DirectionPredictions, FEATURE_SETS, forecast_prices

MAX_DEPTHS = (30, 50, 100)


def _fit_tree(depth: int, features: np.ndarray, labels: np.ndarray) -> XGBClassifier:
    model = XGBClassifier(
        n_estimators=50,
        max_depth=depth,
        learning_rate=0.1,
        min_child_weight=3,
        subsample=0.7,
        colsample_bytree=0.7,
        reg_alpha=1,
        reg_lambda=1,
        tree_method='hist',
        random_state=0,
        n_jobs=1,
    )
    return model.fit(features, labels)


def _predict_up(
    depth: int,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    _validation_features: np.ndarray,
    _validation_labels: np.ndarray,
    test_features: np.ndarray,
) -> DirectionPredictions:
    train = train_features.reshape(len(train_features), -1)
    test = test_features.reshape(len(test_features), -1)
    model = _fit_tree(depth, train, train_labels)
    return DirectionPredictions(model.predict_proba(test)[:, 1], f'Depth {depth}')


def trees(*, report: bool = True) -> dict[int, pd.DataFrame]:
    return forecast_prices(tuple(partial(_predict_up, depth) for depth in MAX_DEPTHS), report=report)


def main(*, show: bool = True) -> None:
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    import matplotlib.pyplot as plt

    forecasts = trees()
    fig, axes = plt.subplots(
        len(forecasts), len(FEATURE_SETS), sharex=True, sharey=True,
        figsize=(14, 9), squeeze=False, layout='constrained',
    )
    fig.suptitle('XGBoost test close estimates by depth')
    depth_styles = {50: '--', 100: ':'}

    for (horizon, prices), row in zip(forecasts.items(), axes):
        for feature_set, ax in zip(FEATURE_SETS, row):
            ax.plot(prices.index, prices['Actual Close'], color='black', label='Actual Close')
            for color_index, depth in enumerate(MAX_DEPTHS):
                label = f'Depth {depth}'
                column = f'{label} ({feature_set})'
                ax.plot(
                    prices.index, prices[column], label=label, color=f'C{color_index}',
                    linestyle=depth_styles.get(depth, '-'), linewidth=1,
                )
            ax.set_title(f'{horizon}-trading-day horizon · {feature_set}')
            ax.set_ylabel('Closing price ($)')

    locator = AutoDateLocator(minticks=4, maxticks=6)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    for ax in axes[-1]:
        ax.set_xlabel('Target date')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=len(labels))
    if show:
        plt.show()


if __name__ == '__main__':
    main()
