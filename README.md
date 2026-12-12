# Look-ahead bias in trading backtests

`backtest-xray` checks Python code for data that a trading strategy could not have had when it made a decision. The scanner reads the source without running the strategy. It reports the line where the timing error occurs and suggests a correction. Rich is its only direct runtime dependency.

The example classifier predicts whether the next price will rise. On [line 19](examples/hall_of_shame/factor_factory.py#L19), its inputs include the next period's return. That gives the classifier a perfect score on random prices, even with the last 20% of observations reserved for testing.

## Timing checks across files and data samples

| Branch | Finding you can reproduce |
|---|---|
| [Cross-file timing summaries](https://github.com/Matt-xyl/backtest-leakage-checker/tree/variant/interfile-summaries) | A source-only trace through an aliased helper ends at t + 1 in the leaking fixture and t − 1 in its causal twin; unsupported control flow abstains. |
| [Numerical prefix canary](https://github.com/Matt-xyl/backtest-leakage-checker/tree/variant/prefix-canary) | In a five-row example, changing the second close from 105 to 104 changes the first leaking feature. A future-only target alone does not flag the feature. |

## Trace the two nearly identical inputs

The closing prices are 100, 105, 103. Assume you decide after each close. Both [the leaking input](examples/timing_pair/tomorrow.py) and [its causal twin](examples/timing_pair/today.py) use tomorrow’s close as the supervised target. Look at which columns each version also passes to the model as features.

| Decision row | Available close | Tomorrow’s target, available later | Leaking feature row | Causal feature row |
|---:|---:|---:|---|---|
| 1 | 100 | 105 | 100, **105** | 100 |
| 2 | 105 | 103 | 105, **103** | 105 |
| 3 | 103 | not yet observed | 103, missing | 103 |

Run `backtest-xray scan examples/timing_pair --format json`. The first file gets one BX001 where it selects its features. The other file only constructs a label, so the scan reports nothing. You still need to check how any separate training program uses that column and whether today's close was available when the strategy made its decision.

## Try it

Run these commands from the checkout with Python 3.10 or later.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e .
backtest-xray demo
backtest-xray scan examples/hall_of_shame/factor_factory.py --format json
backtest-xray scan examples/hall_of_shame --format markdown > review.md
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The demo scans three deliberately broken AI-generated strategies that use synthetic prices. You can scan the files without market data or any of the trading libraries they import.

## What it finds

| Rule | Broken | Fixed | What changes |
| --- | --- | --- | --- |
| **BX001** · FATAL LEAK | `X = bars[["lag", "forward_return"]]` | `X = bars[["lag"]]` | A future outcome can train the model as its target. Feeding it into X reveals the answer. Tracks forward shifts, loop-index offsets and full-history tail reads in features. |
| **BX002** · FATAL LEAK | `scaler.fit_transform(X)` | `scaler.fit(X_train).transform(X)` | Fit parameters on training rows. For online features, replace a full-history reduction such as `close.mean()` with `close.expanding().mean()`. |
| **BX003** · FATAL LEAK | `close.rolling(9, center=True).mean().bfill()` | `close.rolling(9).mean()` | A trailing window leaves the warm-up rows missing. For completed time bars, stamp aggregates at the right edge and make interval membership explicit. |
| **BX004** · ILLUSION | `close.pct_change() * signal` | `close.pct_change() * signal.shift(1)` | A close-derived decision can take exposure to the following interval. Also checks vectorbt entries, exits and order sizes, explicit pandas fills, and Backtrader close-on-close execution. |
| **BX005** · SUSPICIOUS | `Portfolio.from_signals(close, entries, fees=0)` | `Portfolio.from_signals(close, entries, fees=commission_rate, slippage=slippage_rate)` | Supply measured per-side rates. Separate findings identify visibly short runs and evaluations without a chronological holdout. |

`Fix` suggests a replacement expression or a one-line edit. You'll need to supply your own training partition or measured costs where a repair calls for them. Freeze the model and strategy choices before evaluating a holdout. The 80/20 split in a suggestion is an example.

## From the terminal

With `backtest-xray demo` running in a terminal 100 columns wide, the three strategies yield eight findings.

```text
backtest-xray
Backtest Delusion Score  60/100
Yesterday would like its tomorrow back.
3 files · 8 findings · 0 input errors

examples/hall_of_shame/auction_oracle.py
BX003       Missing history filled from the future
FATAL LEAK  L13:45  slow = bars["Close"].rolling(32).mean().bfill()
            A later observation fills an earlier missing value.
Fix         bars['Close'].rolling(32).mean().ffill()
BX004       Close-derived decision trades its own bar
ILLUSION    L15:5  bars["fill_price"] = bars["Open"].where(signal & ~signal.shift(1,
            fill_value=False))
            The close-dependent decision selects an execution price on the same row.
Fix         bars['Open'].where((signal & ~signal.shift(1, fill_value=False)).shift(1,
            fill_value=False))

examples/hall_of_shame/factor_factory.py
BX001       Future outcome enters the feature path
FATAL LEAK  L19:5  features = bars[["momentum", "volatility", "forward_return"]]
            This input includes a future outcome constructed on line 15.
Fix         bars[['momentum', 'volatility']]
BX002       Preprocessor sees beyond the training window
FATAL LEAK  L21:31  scaled = StandardScaler().fit_transform(features)
            The fitted transformer has no visible training-only input.
Fix         StandardScaler().fit(features.iloc[:split]).transform(features)

examples/hall_of_shame/noon_reversion.py
BX005       Short backtest sample
SUSPICIOUS  L12:20  close = prices.tail(80)
            The simulation on line 16 receives at most 80 bars (review threshold: 100).
Fix         prices
BX003       Centered window borrows future bars
FATAL LEAK  L13:22  baseline = close.rolling(9, center=True).mean()
            The window extends beyond its output timestamp.
Fix         close.rolling(9, center=False)
BX005       Trading costs need a second look
SUSPICIOUS  L16:26  return vbt.Portfolio.from_signals(close, entries, exits, fees=0.0, slippage=0.0,
            freq="1h")
            Explicit zero for fees, slippage.
Fix         vbt.Portfolio.from_signals(close, entries, exits, freq='1h', fees=commission_rate,
            slippage=slippage_rate)
BX005       No chronological holdout visible at this run
SUSPICIOUS  L16:26  return vbt.Portfolio.from_signals(close, entries, exits, fees=0.0, slippage=0.0,
            freq="1h")
            No later, held-out time segment reaches this simulation or its evaluation.
Fix         holdout_returns = (vbt.Portfolio.from_signals(close, entries, exits, fees=0.0,
            slippage=0.0, freq='1h')).returns().iloc[len(close) * 4 // 5:]
```

## Use it in review

Give `scan` one or more files or directories. It scans each path once, even if the arguments overlap, then sorts the findings by file and source location. `--format terminal` is the default. For scripts, JSON includes a schema version, per-file scores, rule IDs, check names, snippets, fixes and input errors. Use Markdown for GitHub comments. Both commands accept `--strict`.

| Exit | Meaning |
| --- | --- |
| `0` | Completed. With `--strict`, every file is free of fatal findings. |
| `1` | Strict mode found at least one BX001, BX002 or BX003. |
| `2` | Invalid arguments or incomplete scan. For input errors, successfully parsed files still appear in the report. |

To try the published hook against a neighboring checkout, run:

```sh
# Run from the strategy repository with pre-commit installed.
pre-commit try-repo ../backtest-xray backtest-xray --all-files
```

To keep using the installed CLI as a hook, add this entry under `repos` in the strategy repository’s `.pre-commit-config.yaml`.

```yaml
- repo: local
  hooks:
    - id: backtest-xray
      name: Audit strategy timing
      entry: backtest-xray scan --strict
      language: system
      types: [python]
      require_serial: true
```

## How the audit works

1. The CLI reads Python source in its declared encoding and calls `ast.parse`. The installed demo loads its packaged source files with `importlib.resources`.
2. The analyzer follows assignments, imported aliases, DataFrame columns, loop cursors, shifts in either direction and visible chronological partitions. Copies and named column selections get their own column maps. At a branch join, the analyzer merges what it knows about each path.
3. Where a value goes determines which rule applies. A negative shift can define a supervised target; if it also enters the features, the scanner reports BX001. A full-history return statistic is valid in a final Sharpe calculation. If the strategy uses that statistic to set a signal, the scanner reports BX002.
4. Each distinct fatal family adds 30 points, BX004 adds 12 and BX005 adds 4. Repeat findings from the same family add no points. Each file's score stops at 100. The highest file score becomes the Backtest Delusion Score, so adding clean files leaves it unchanged.

### What the scanner can establish

The rules assume chronological rows and conventional bar timestamps for named OHLC fields. The scanner handles right-labeled resamples, row-wise reductions, expanding windows and recognized training prefixes separately. For a same-bar trade, check whether a trailing window already includes the current close.

BX005 flags runs with fewer than 100 *visible input bars*. It counts the bars passed to the backtest and ignores indicator lookback lengths for this check. A declared cost parameter counts as evidence of a cost model, even if the rate comes from runtime configuration. A later slice can show when evaluation happened. The scanner can't tell if you tuned parameters on that slice.

Dynamic column names, custom wrappers and calls across files can hide timing errors from the scanner. External broker settings, actual timestamps and live fills can change what happened at execution. A score of zero means none of the implemented rules found an issue in the parsed source. Use the score to decide what to review first; it has no statistical calibration to trading performance.

Timing references: [pandas resampling](https://pandas.pydata.org/docs/user_guide/timeseries.html#resampling) · [scikit-learn data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) · [vectorbt signal timing](https://vectorbt.dev/api/portfolio/base/#vectorbt.portfolio.base.Portfolio.from_signals) · [Backtrader broker execution](https://www.backtrader.com/docu/broker/)

## Development

```sh
python -m pip install -e '.[dev]'
pytest -q
ruff check .
backtest-xray scan --strict src
```

When you change a rule, add the smallest script that leaks and a matching example that uses only information available at the decision. CI also builds a wheel from the source distribution, installs it in a fresh environment and runs the three demo audits outside the checkout.

[MIT License](LICENSE)
