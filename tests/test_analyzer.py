"""Public rule IDs, timing counterexamples and complete zero-finding strategies."""

import ast
from textwrap import dedent

import pytest

from backtest_xray import audit_source


def audit(source):
    return audit_source(dedent(source).strip(), "strategy.py")


@pytest.mark.parametrize(
    ("rule", "check", "source"),
    [
        ("BX001", "future-shift", 'HORIZON = 3\nalpha = df["Close"].shift(-HORIZON)'),
        ("BX001", "future-index", "for bar in range(n):\n    obs = df.iloc[bar + 2, 1]"),
        ("BX001", "future-index", 'df["signal"] = df["Close"].iloc[-1]'),
        (
            "BX001",
            "label-in-features",
            'df["label"] = close.shift(-1)\nX = df.loc[:, ["lag", "label"]]',
        ),
        (
            "BX002",
            "global-fit",
            "from sklearn.preprocessing import StandardScaler as S\nX = S().fit_transform(df)",
        ),
        *[
            ("BX002", "global-statistic", f"alpha = close.{method}")
            for method in ("mean()", "std()", "min()", "max()", "rank()", "quantile(.9)")
        ],
        ("BX003", "backfill", 'alpha = df.fillna(method="bfill")'),
        ("BX003", "centered-window", "alpha = close.rolling(13, center=True).mean()"),
        (
            "BX003",
            "early-bin",
            'alpha = close.resample("15min").last().reindex(df.index, method="ffill")',
        ),
        ("BX004", "same-bar", "signal = close > 2\nfill_price = df.Open.where(signal)"),
        ("BX004", "same-bar", 'df.loc[close > 2, "fill_price"] = df.Close'),
        ("BX004", "same-bar", "signal = close > 2\nstrategy_returns = signal * close.pct_change()"),
        ("BX005", "costs", "vbt.Portfolio.from_orders(close, fees=0, slippage=0)"),
        ("BX005", "sample-size", "vbt.Portfolio.from_orders(close.iloc[-30:])"),
        ("BX005", "holdout", "vbt.Portfolio.from_orders(close, fees=commission)"),
    ],
)
def test_published_rule_contract(rule, check, source):
    findings = [f for f in audit(source).findings if f.check == check]
    assert findings
    expected = {
        "BX001": "FATAL LEAK",
        "BX002": "FATAL LEAK",
        "BX003": "FATAL LEAK",
        "BX004": "ILLUSION",
        "BX005": "SUSPICIOUS",
    }
    for hit in findings:
        assert (hit.rule_id, hit.severity) == (rule, expected[rule])
        assert hit.line > 0 and hit.column > 0
        assert hit.snippet == source.splitlines()[hit.line - 1].strip()
        assert len(hit.fix.splitlines()) == 1
        ast.parse(hit.fix)


@pytest.mark.parametrize(
    "source",
    [
        """
    from sklearn.preprocessing import StandardScaler
    bars["target"] = bars["Close"].shift(-1)
    bars["vol"] = bars.Close.pct_change().expanding().std()
    X = bars[["vol"]]
    scaler = StandardScaler().fit(X.iloc[:cut])
    model.fit(scaler.transform(X.iloc[:cut-1]), bars.target.iloc[:cut-1])
    accuracy = model.score(scaler.transform(X.iloc[cut:]), bars.target.iloc[cut:])
    """,
        """
    import vectorbt as vbt
    close = bars.Close.sort_index().iloc[cut:]
    signal = close > close.expanding().mean()
    entries = signal.shift(1, fill_value=False)
    exits = (~signal).shift(1, fill_value=False)
    pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.0004, slippage=0.0002)
    """,
        """
    test = df.iloc[cut:]
    held = (test.Close > test.Close.rolling(20).mean()).shift(1, fill_value=False).astype(float)
    net = held * test.Close.pct_change() - held.diff().fillna(held).abs() * commission_rate
    sharpe = net.mean() / net.std()
    """,
        """
    bars["label"] = close.shift(-2)
    safe = bars.copy()
    safe["label"] = close.shift(1)
    X = safe[["label"]]
    model.fit(X, bars["label"])
    """,
        """
    for i in range(5, len(df)):
        signal = df.Close.iloc[:i+1].iloc[-1] > df.Close.iloc[i-4:i+1].mean()
    """,
        """
    last_quote = df.Close.iloc[-1]
    print(last_quote)
    """,
        """
    threshold = close.resample("15min", label="right", closed="right").mean()
    signal = close > threshold.reindex(close.index, method="ffill")
    """,
    ],
)
def test_causal_strategies_have_zero_findings(source):
    report = audit(source)
    assert report.findings == ()
    assert report.score == 0


def test_using_leak_before_compensating_shift_keeps_evidence():
    assert audit("X = close.shift(-1)\nsafe = X.shift(1)").findings


def test_unicode_columns_and_multiline_method_location():
    source = "価格 = (\n    df.Close\n    .shift(-1)\n)"
    (hit,) = audit(source).findings
    assert (hit.line, hit.column, hit.snippet) == (3, 6, ".shift(-1)")
    (hit,) = audit("価格 = close.shift(-1)").findings
    assert hit.column == 12


def test_scoring_is_bounded_and_repeated_sites_do_not_inflate_it():
    leak = "signal = close.shift(-1)\n"
    assert audit(leak * 10).score == audit(leak).score == 30
    source = leak + "a = close.mean()\nb = close.bfill()\nc = (close > 2) * close.pct_change()"
    assert audit(source).score == 100


def test_later_reassignment_and_separate_function_scope():
    report = audit("""
    def label_frame(df):
        df["y"] = df.Close.shift(-1)
    def train(df):
        X = df[["y"]]
        model.fit(X, df["target"])
    """)
    assert not report.findings


def test_assign_callable_tracks_new_columns_in_keyword_order():
    report = audit("""
    df = df.assign(target=lambda bar: bar.Close.shift(-1), feature=lambda bar: bar.target)
    """)
    assert {f.rule_id for f in report.findings} == {"BX001"}
    assert not audit(
        "df = df.assign(target=lambda bar: bar.Close.shift(-1), feature=lambda bar: bar.Close.shift(1))"
    ).findings


def test_concat_and_numpy_multiplication_keep_feature_lineage():
    report = audit("""
    y = close.shift(-1)
    X = pd.concat([close.shift(1), y], axis=1)
    signal = close > 100
    pnl = np.multiply(close.pct_change(), signal)
    """)
    assert {"label-in-features", "same-bar", "costs"} <= {f.check for f in report.findings}


def test_normal_and_close_on_close_backtrader_orders_differ():
    body = """
    import backtrader as bt
    class Trend(bt.Strategy):
        def next(self):
            if self.data.close[0] > self.data.open[0]:
                self.buy()
    engine = bt.Cerebro()
    engine.addstrategy(Trend)
    engine.broker.set_coc(CHEAT)
    engine.run()
    """
    assert "BX004" in {f.rule_id for f in audit(body.replace("CHEAT", "True")).findings}
    assert "BX004" not in {f.rule_id for f in audit(body.replace("CHEAT", "False")).findings}


def test_fit_on_observed_timeseries_folds():
    report = audit("""
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.preprocessing import StandardScaler
    for train_i, test_i in TimeSeriesSplit().split(df):
        train = df.iloc[train_i]
        test = df.iloc[test_i]
        scaler = StandardScaler().fit(train)
        scaled = scaler.transform(test)
        pf = vbt.Portfolio.from_orders(test.Close, fees=commission_rate)
    """)
    assert report.findings == ()
