"""Small execution examples with explicit bar timing and trading assumptions."""

from textwrap import dedent

import pytest

from backtest_xray import audit_source


def rules(source):
    report = audit_source(dedent(source).strip(), path="strategy.py")
    return {finding.check for finding in report.findings}


@pytest.mark.parametrize("delay, same_bar", [("", True), (".shift(1)", False)])
def test_vectorbt_close_signal_timing(delay, same_bar):
    findings = rules(f"""
        import vectorbt as vbt
        close = data["Close"]
        entries = (close > close.rolling(20).mean()){delay}
        exits = (close < close.rolling(20).mean()){delay}
        portfolio = vbt.Portfolio.from_signals(close, entries=entries, exits=exits,
                                               fees=0.001, slippage=0.0005)
    """)
    assert ("same-bar" in findings) == same_bar


@pytest.mark.parametrize("delay, same_bar", [("", True), (".shift(1)", False)])
def test_backward_returns_require_preexisting_position(delay, same_bar):
    findings = rules(f"""
        close = data["Close"]
        signal = (close > close.rolling(10).mean()).astype(float)
        asset_returns = close.pct_change()
        strategy_returns = asset_returns * signal{delay}
    """)
    assert ("same-bar" in findings) == same_bar


def test_backtrader_standard_market_order_uses_next_bar():
    findings = rules("""
        import backtrader as bt
        class Trend(bt.Strategy):
            def next(self):
                if self.data.close[0] > self.data.close[-1]:
                    self.buy()
        cerebro = bt.Cerebro()
        cerebro.addstrategy(Trend)
        cerebro.adddata(feed)
        cerebro.broker.setcommission(commission=0.001)
        cerebro.broker.set_slippage_perc(0.0005)
        cerebro.run()
    """)
    assert "same-bar" not in findings
    assert "costs" not in findings


@pytest.mark.parametrize(
    "cost_args, expect_warning",
    [
        ("", True),
        (", fees=0.0, slippage=0.0", True),
        (", fees=0.001, slippage=0.0005", False),
    ],
)
def test_fee_blindness_at_portfolio_construction(cost_args, expect_warning):
    findings = rules(f"""
        import vectorbt as vbt
        close = data["Close"]
        entries = (close > close.rolling(20).mean()).shift(1)
        portfolio = vbt.Portfolio.from_signals(close, entries=entries{cost_args})
    """)
    assert ("costs" in findings) == expect_warning


def test_visibly_short_backtest_and_no_holdout():
    findings = rules("""
        import vectorbt as vbt
        close = data["Close"].tail(60)
        entries = (close > close.rolling(10).mean()).shift(1)
        portfolio = vbt.Portfolio.from_signals(close, entries=entries,
                                               fees=0.001, slippage=0.0005)
    """)
    assert {"sample-size", "holdout"} <= findings


def test_indicator_window_is_not_backtest_sample_size():
    findings = rules("""
        import vectorbt as vbt
        close = data["Close"]
        entries = (close > close.rolling(20).mean()).shift(1)
        portfolio = vbt.Portfolio.from_signals(close, entries=entries)
    """)
    assert "sample-size" not in findings


def test_chronological_holdout_used_for_portfolio():
    findings = rules("""
        import vectorbt as vbt
        close = data["Close"].sort_index()
        split = int(len(close) * 0.8)
        train = close.iloc[:split]
        test = close.iloc[split:]
        threshold = train.median()
        entries = (test > threshold).shift(1)
        portfolio = vbt.Portfolio.from_signals(test, entries=entries,
                                               fees=0.001, slippage=0.0005)
    """)
    assert "holdout" not in findings


def test_delayed_entry_does_not_make_same_close_exit_safe():
    findings = rules("""
        import vectorbt as vbt
        close = data["Close"]
        entries = (close > close.rolling(20).mean()).shift(1)
        exits = close < close.rolling(20).mean()
        portfolio = vbt.Portfolio.from_signals(close, entries=entries, exits=exits)
    """)
    assert "same-bar" in findings


def test_unused_holdout_does_not_validate_full_history_portfolio():
    findings = rules("""
        import vectorbt as vbt
        close = data["Close"].sort_index()
        split = int(len(close) * 0.8)
        train = close.iloc[:split]
        test = close.iloc[split:]
        entries = (close > close.rolling(20).mean()).shift(1)
        portfolio = vbt.Portfolio.from_signals(close, entries=entries)
    """)
    assert "holdout" in findings
