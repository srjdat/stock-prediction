from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from xgboost import XGBClassifier

from data_init import DirectionPredictions, FEATURE_SETS, forecast_prices

MAX_DEPTHS = (2, 5, 10, 50, 100)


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
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    test_features: np.ndarray,
) -> DirectionPredictions:
    train = train_features.reshape(len(train_features), -1)
    test = test_features.reshape(len(test_features), -1)
    labeled = np.isfinite(validation_labels)
    validation = validation_features[labeled].reshape(labeled.sum(), -1)
    models = {depth: _fit_tree(depth, train, train_labels) for depth in MAX_DEPTHS}
    selected = min(
        models,
        key=lambda depth: log_loss(
            validation_labels[labeled], models[depth].predict_proba(validation)[:, 1], labels=[0, 1]
        ),
    )
    return DirectionPredictions(models[selected].predict_proba(test)[:, 1], f'Depth {selected}')


def trees() -> dict[int, pd.DataFrame]:
    return forecast_prices((_predict_up,))


def main(*, show: bool = True) -> None:
    forecasts = trees()
    fig, axes = plt.subplots(
        len(forecasts), len(FEATURE_SETS), sharex=True, sharey=True,
        figsize=(14, 9), squeeze=False, layout='constrained',
    )
    fig.suptitle('XGBoost test close estimates at validation-selected depths')
    depth_styles = {50: '--', 100: ':'}
    legend = {}

    for (horizon, prices), row in zip(forecasts.items(), axes):
        for feature_set, ax in zip(FEATURE_SETS, row):
            actual, = ax.plot(prices.index, prices['Actual Close'], color='black', label='Actual Close')
            legend['Actual Close'] = actual
            for color_index, depth in enumerate(MAX_DEPTHS):
                label = f'Depth {depth}'
                column = f'{label} ({feature_set})'
                if column in prices:
                    line, = ax.plot(prices.index, prices[column], label=label, color=f'C{color_index}',
                                    linestyle=depth_styles.get(depth, '-'), linewidth=1)
                    legend[label] = line
            ax.set_title(f'{horizon}-trading-day horizon · {feature_set}')
            ax.set_ylabel('Closing price ($)')

    locator = AutoDateLocator(minticks=4, maxticks=6)
    axes[-1, 0].xaxis.set_major_locator(locator)
    axes[-1, 0].xaxis.set_major_formatter(ConciseDateFormatter(locator))
    for ax in axes[-1]:
        ax.set_xlabel('Target date')
    fig.legend(legend.values(), legend.keys(), loc='outside lower center', ncols=len(legend))
    if show:
        plt.show()


if __name__ == '__main__':
    main()
