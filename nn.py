from copy import deepcopy
from functools import partial

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn

from data_init import DirectionPredictions, FEATURE_SETS, forecast_prices


class DirectionMLP(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x.flatten(start_dim=1))


class DirectionLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size=64, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        sequence, _ = self.lstm(x)
        return self.head(sequence[:, -1])


def _predict_up(
    model_type: type[nn.Module],
    label: str,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    validation_features: np.ndarray,
    validation_labels: np.ndarray,
    test_features: np.ndarray,
) -> DirectionPredictions:
    n_features = train_features.shape[-1]
    scaler = StandardScaler().fit(train_features.reshape(-1, n_features))

    def scaled_tensor(features: np.ndarray) -> torch.Tensor:
        scaled = scaler.transform(features.reshape(-1, n_features)).reshape(features.shape)
        return torch.as_tensor(scaled, dtype=torch.float32)

    x_train = scaled_tensor(train_features)
    y_train = torch.as_tensor(train_labels, dtype=torch.float32).reshape(-1, 1)
    labeled = np.isfinite(validation_labels)
    x_validation = scaled_tensor(validation_features[labeled])
    y_validation = torch.as_tensor(validation_labels[labeled], dtype=torch.float32).reshape(-1, 1)
    input_size = x_train.shape[1] * n_features if model_type is DirectionMLP else n_features
    model = model_type(input_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best_loss = float('inf')
    best_state = None
    patience = 0

    for _ in range(20):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(x_validation), y_validation).item()
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
            if patience >= 4:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        probabilities = model(scaled_tensor(test_features)).sigmoid().squeeze(-1).numpy()
    return DirectionPredictions(probabilities, label)


def neural(*, report: bool = True) -> dict[int, pd.DataFrame]:
    torch.manual_seed(0)
    return forecast_prices((
        partial(_predict_up, DirectionMLP, 'MLP'),
        partial(_predict_up, DirectionLSTM, 'LSTM'),
    ), report=report)


def main(*, show: bool = True):
    from matplotlib.dates import AutoDateLocator, ConciseDateFormatter
    import matplotlib.pyplot as plt

    torch.set_num_threads(1)
    forecasts = neural()
    fig, axes = plt.subplots(
        len(forecasts), len(FEATURE_SETS), sharex=True, sharey=True,
        figsize=(14, 9), squeeze=False, layout='constrained',
    )
    fig.suptitle('Neural network close estimates on the test period')
    for (horizon, prices), row in zip(forecasts.items(), axes):
        for feature_set, ax in zip(FEATURE_SETS, row):
            ax.plot(prices.index, prices['Actual Close'], color='black', label='Actual Close')
            for model in ('MLP', 'LSTM'):
                ax.plot(prices.index, prices[f'{model} ({feature_set})'], label=model, linewidth=1)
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
