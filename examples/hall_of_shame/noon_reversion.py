"""A vectorbt mean-reversion experiment on a liquid ETF's synthetic hourly bars."""

import numpy as np
import pandas as pd
import vectorbt as vbt


def run():
    rng = np.random.default_rng(44)
    index = pd.date_range("2023-05-01", periods=720, freq="h")
    prices = pd.Series(100 * np.exp(rng.normal(0, 0.004, len(index)).cumsum()), index=index)
    close = prices.tail(80)
    baseline = close.rolling(9, center=True).mean()
    entries = (close < baseline * 0.997).shift(1, fill_value=False)
    exits = (close > baseline).shift(1, fill_value=False)
    return vbt.Portfolio.from_signals(close, entries, exits, fees=0.0, slippage=0.0, freq="1h")


if __name__ == "__main__":
    print(run().stats().to_string())
