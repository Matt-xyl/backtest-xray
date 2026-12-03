"""A pandas crossover that prices entries at the opening auction."""

import numpy as np
import pandas as pd


def run():
    rng = np.random.default_rng(8)
    idx = pd.bdate_range("2021-01-04", periods=780)
    close = pd.Series(90 * np.exp(rng.normal(0, 0.013, len(idx)).cumsum()), index=idx)
    bars = pd.DataFrame({"Close": close, "Open": close.shift(1) * (1 + rng.normal(0, 0.002, len(idx)))})
    fast = bars["Close"].rolling(8).mean()
    slow = bars["Close"].rolling(32).mean().bfill()
    signal = fast > slow
    bars["fill_price"] = bars["Open"].where(signal & ~signal.shift(1, fill_value=False))
    return bars["fill_price"].dropna()


if __name__ == "__main__":
    print(run().tail().to_string())
