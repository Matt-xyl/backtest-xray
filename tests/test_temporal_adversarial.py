"""Pairs of snippets with similar syntax and different information timing."""

from textwrap import dedent

import pytest

from backtest_xray import audit_source


def matches(source, rule):
    report = audit_source(dedent(source).strip(), path="strategy.py")
    return [finding for finding in report.findings if finding.check == rule]


def test_keyword_shift_and_repair_location():
    source = '''
        df["signal"] = df.close.shift(periods=-2)
        df["lag"] = df.close.shift(periods=2)
    '''
    hits = matches(source, "future-shift")
    assert [hit.line for hit in hits] == [1]
    assert hits[0].fix


@pytest.mark.parametrize("offset, leaks", [("i + 2", True), ("i - 2", False)])
def test_loop_position_direction(offset, leaks):
    source = f'''
        for i in range(2, len(df) - 2):
            signal = df.close.iloc[{offset}] > df.close.iloc[i]
    '''
    assert bool(matches(source, "future-index")) is leaks


@pytest.mark.parametrize("column, leaks", [("forward_return", True), ("lag", False)])
def test_features_and_supervised_targets_have_distinct_roles(column, leaks):
    source = f'''
        df["forward_return"] = df.close.shift(-1) / df.close - 1
        df["lag"] = df.close.shift(1)
        X = df[["{column}"]]
        y = df["forward_return"]
        model.fit(X, y)
    '''
    assert bool(matches(source, "label-in-features")) is leaks


@pytest.mark.parametrize("fitted, leaks", [("X", True), ("X_train", False)])
def test_scaler_fit_boundary(fitted, leaks):
    source = f'''
        from sklearn.preprocessing import StandardScaler
        X = df[["close", "volume"]]
        X_train = X.iloc[:split]
        X_test = X.iloc[split:]
        scaler = StandardScaler()
        scaler.fit({fitted})
        test_scaled = scaler.transform(X_test)
    '''
    assert bool(matches(source, "global-fit")) is leaks


def test_full_history_threshold_is_a_leak():
    assert matches('df["signal"] = df.close > df.close.mean()', "global-statistic")


@pytest.mark.parametrize("source", [
    'df["signal"] = df[["bid", "ask"]].mean(axis=1) > df.close',
    'df["signal"] = df.close > df.groupby("date")["close"].transform("mean")',
    'df["signal"] = df.close > df.close.expanding().mean()',
    'sharpe = returns.mean() / returns.std()\nprint(sharpe)',
])
def test_reductions_that_do_not_leak(source):
    assert not matches(source, "global-statistic")


@pytest.mark.parametrize("center, leaks", [("True", True), ("False", False)])
def test_centered_window(center, leaks):
    source = f'df["signal"] = df.close.rolling(7, center={center}).mean()'
    assert bool(matches(source, "centered-window")) is leaks


@pytest.mark.parametrize("method, leaks", [("bfill", True), ("ffill", False)])
def test_fill_direction(method, leaks):
    source = f'df["signal"] = df.close.{method}()'
    assert bool(matches(source, "backfill")) is leaks


@pytest.mark.parametrize("label, leaks", [("left", True), ("right", False)])
def test_aggregate_availability_when_aligned_to_intraday_bars(label, leaks):
    source = f'''
        daily = df.close.resample("1D", closed="left", label="{label}").max()
        df["signal"] = daily.reindex(df.index, method="ffill") < df.close
    '''
    assert bool(matches(source, "early-bin")) is leaks


def test_exclusive_slice_stop_only_includes_current_bar():
    source = '''
        for i in range(4, len(df)):
            signal = df.close.iloc[i - 4:i + 1].mean()
    '''
    assert not matches(source, "future-index")


def test_shifting_columns_keeps_information_on_same_bar():
    source = 'levels = quotes[["bid", "ask"]].shift(periods=-1, axis="columns")'
    assert not matches(source, "future-shift")


def test_partially_cancelled_shift_chain_keeps_remaining_lead():
    source = 'df["signal"] = df.close.shift(-1).shift(-1).shift(1)'
    assert matches(source, "future-shift")


def test_intraday_grouped_by_calendar_day_leaks_closing_data():
    source = '''
        intraday = df.resample("1min", label="right").last()
        daily_mean = intraday.groupby(intraday.index.date)["close"].transform("mean")
        signal = intraday.close > daily_mean
    '''
    assert matches(source, "global-statistic")
