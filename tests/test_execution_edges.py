"""Boundary cases for cost detection and execution repairs."""

import ast

from backtest_xray import audit_source


def checks(source, check):
    return [item for item in audit_source(source).findings if item.check == check]


def test_positional_costs_and_default_none():
    prefix = "from vectorbt import Portfolio\n"
    call = "Portfolio.from_orders(close, size, None, None, None, {})"
    assert not checks(prefix + call.format("0.001"), "costs")
    for default in ("None", "0.0"):
        finding, = checks(prefix + call.format(default), "costs")
        ast.parse(finding.fix)
        assert "commission_rate" in finding.fix


def test_nonzero_commission_with_zero_slippage_models_friction():
    assert not checks("from vectorbt import Portfolio\nPortfolio.from_orders(close, fees=0.001, slippage=0)", "costs")


def test_zero_turnover_charge_cannot_clear_cost_warning():
    source = "position = (close > close.rolling(5).mean()).shift(1)\ngross = position * close.pct_change()\nnet = gross - position.diff().abs() * 0 * commission_rate"
    assert checks(source, "costs")


def test_first_signal_after_delay_is_false():
    source = "from vectorbt import Portfolio\nentries = close > close.rolling(5).mean()\nPortfolio.from_signals(close, entries)"
    finding, = checks(source, "same-bar")
    assert "fill_value=False" in finding.fix
    ast.parse(finding.fix)


def test_known_unpacked_zero_fees_and_unknown_options():
    prefix = "from vectorbt import Portfolio\n"
    call = "Portfolio.from_signals(close, entries, **options)"
    assert checks(prefix + "options = {'fees': 0}\n" + call, "costs")
    assert not checks(prefix + call, "costs")


def test_vectorbt_holdout_uses_actual_results():
    source = "from vectorbt import Portfolio\nPortfolio.from_signals(custom_close, custom_entries)"
    finding, = checks(source, "holdout")
    assert "custom_close, custom_entries" in finding.fix
    assert ".returns().iloc" in finding.fix
    ast.parse(finding.fix)
