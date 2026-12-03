"""A direction classifier with a chronological holdout and a contaminated feature matrix."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def run():
    rng = np.random.default_rng(27)
    close = pd.Series(100 * np.exp(rng.normal(0, 0.009, 820).cumsum()), name="close")
    bars = close.to_frame()
    bars["momentum"] = close.pct_change(5)
    bars["volatility"] = close.pct_change().rolling(20).std()
    bars["forward_return"] = close.shift(-1) / close - 1
    bars = bars.dropna()

    # A numeric-column shortcut quietly retains the outcome.
    features = bars[["momentum", "volatility", "forward_return"]]
    split = int(len(bars) * 0.8)
    scaled = StandardScaler().fit_transform(features)
    labels = (bars["forward_return"] > 0).astype(int)
    model = LogisticRegression()
    model.fit(scaled[: split - 1], labels.iloc[: split - 1])
    return model.score(scaled[split:], labels.iloc[split:])


if __name__ == "__main__":
    print(f"Holdout accuracy {run():.1%}")
