# backtest-xray

**This classifier scores 100% on random prices. Find the column that gave it tomorrow.**


The bundled classifier reserves the last 20% of its history for testing. Its feature list also contains the return it’s trying to predict. The holdout looks impeccable until you read line 19.

Point `backtest-xray` at a Python file or a directory. It traces prices, labels, fitted transforms and orders through the source, then prints the line where the timing breaks and a one-line repair. It reads source without importing the strategy. Rich is the only direct runtime dependency. The audit runs offline.

## Branches & Major Variants

| Branch | Finding you can reproduce |
|---|---|
| [Cross-file timing summaries](https://github.com/Matt-xyl/backtest-xray/tree/variant/interfile-summaries) | A source-only trace through an aliased helper ends at t + 1 in the leaking fixture and t − 1 in its causal twin; unsupported control flow abstains. |
| [Numerical prefix canary](https://github.com/Matt-xyl/backtest-xray/tree/variant/prefix-canary) | In a five-row example, changing the second close from 105 to 104 changes the first leaking feature. A future-only target alone does not flag the feature. |

## Trace the two nearly identical inputs

The close series is 100, 105, 103. Suppose a decision is made **after** each close. Both [the leaking input](examples/timing_pair/tomorrow.py) and [its causal twin](examples/timing_pair/today.py) compute tomorrow’s close as a supervised target. They differ in one place: the columns sent to the model.

| Decision row | Available close | Tomorrow’s target, available later | Leaking feature row | Causal feature row |
|---:|---:|---:|---|---|
| 1 | 100 | 105 | 100, **105** | 100 |
| 2 | 105 | 103 | 105, **103** | 105 |
| 3 | 103 | not yet observed | 103, missing | 103 |

Run `backtest-xray scan examples/timing_pair --format json`. The leaking input gets one BX001 at the feature selection. The other file has no finding: constructing a label isn't the same as using it as a feature. A scanner cannot infer how a separate training program uses the column or whether today's close was actually available at the decision time. No finding is not a pass on either question.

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

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. The demo reads three deliberately broken AI-generated strategies using synthetic prices. Scanning them requires neither market data nor the trading libraries they import.

## What it finds

| Rule | Broken | Fixed | What changes |
| --- | --- | --- | --- |
| **BX001** · FATAL LEAK | `X = bars[["lag", "forward_return"]]` | `X = bars[["lag"]]` | A future outcome can train the model as its target. Feeding it into X reveals the answer. Tracks forward shifts, loop-index offsets and full-history tail reads in features. |
| **BX002** · FATAL LEAK | `scaler.fit_transform(X)` | `scaler.fit(X_train).transform(X)` | Fit parameters on training rows. For online features, replace a full-history reduction such as `close.mean()` with `close.expanding().mean()`. |
| **BX003** · FATAL LEAK | `close.rolling(9, center=True).mean().bfill()` | `close.rolling(9).mean()` | A trailing window leaves the warm-up rows missing. For completed time bars, stamp aggregates at the right edge and make interval membership explicit. |
| **BX004** · ILLUSION | `close.pct_change() * signal` | `close.pct_change() * signal.shift(1)` | A close-derived decision can take exposure to the following interval. Also checks vectorbt entries, exits and order sizes, explicit pandas fills, and Backtrader close-on-close execution. |
| **BX005** · SUSPICIOUS | `Portfolio.from_signals(close, entries, fees=0)` | `Portfolio.from_signals(close, entries, fees=commission_rate, slippage=slippage_rate)` | Supply measured per-side rates. Separate findings identify visibly short runs and evaluations without a chronological holdout. |

`Fix` is a replacement expression or one-line edit for the reported check. Some repairs require research inputs such as a training partition or measured costs. Freeze model and strategy choices before evaluating a holdout. An 80/20 slice printed in a suggestion is an example evaluation boundary.

## From the terminal

Captured from `backtest-xray demo` at 100 columns. The three strategies share eight findings.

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

`scan` accepts multiple files and directories, sorts findings by file and source location, and scans overlapping paths once. `--format terminal` is the default. JSON includes a schema version, per-file scores, rule IDs, named checks, snippets, fixes, and input errors. Markdown renders those same findings in GitHub comments. Both commands accept `--strict`.

| Exit | Meaning |
| --- | --- |
| `0` | Completed. With `--strict`, every file is free of fatal findings. |
| `1` | Strict mode found at least one BX001, BX002 or BX003. |
| `2` | Invalid arguments or incomplete scan. For input errors, successfully parsed files still appear in the report. |

Run the published hook manifest directly against a neighboring checkout.

```sh
# Run from the strategy repository with pre-commit installed.
pre-commit try-repo ../backtest-xray backtest-xray --all-files
```

For a persistent hook using the installed CLI, add this entry under `repos` in the strategy repository’s `.pre-commit-config.yaml`.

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

1. **Read and parse.** The CLI reads Python source using its declared encoding and calls `ast.parse`. The installed demo reads packaged source files using `importlib.resources`.
2. **Track availability.** The analyzer tracks assignments, imported aliases, DataFrame columns, loop cursors, positive and negative shifts, and visible chronological partitions. Copies and named column selections carry their own column maps. Branches merge tracked facts.
3. **Check the consumer.** A negative shift confined to a supervised target is legitimate. The same value entering a feature selection produces BX001. Aggregating returns for a final Sharpe calculation is legitimate too. Using that full-history statistic to set a signal produces BX002.
4. **Score each file.** Each distinct fatal family adds 30, BX004 adds 12, and BX005 adds 4. Repeated sightings of the same family add evidence without adding points. Scores cap at 100. The overall **Backtest Delusion Score** is the highest file score. Adding clean files cannot dilute it.

### What the scanner can establish

The rules assume rows are in chronological order and named OHLC fields use conventional bar timestamps. Right-labeled resamples, row-wise reductions, expanding windows and recognized training prefixes have distinct handling. A trailing window can still use the current close, which matters for same-bar trades.

BX005 uses a review threshold of fewer than 100 *visible input bars*. An indicator’s lookback length does not count as the backtest length. A declared cost parameter counts as evidence of a cost model, even when its magnitude comes from runtime configuration. A later slice can provide evidence of evaluation timing. Parameter tuning on that slice remains invisible to the scanner.

Dynamic column names, custom wrappers, inter-file calls, external broker settings, actual timestamps, and live fill quality can hide or change a result. A score of zero means the implemented patterns found no issue in the parsed source. The score is a review priority, with no statistical calibration to trading performance.

The timing conventions follow the upstream documentation. [pandas resampling](https://pandas.pydata.org/docs/user_guide/timeseries.html#resampling) · [scikit-learn data leakage](https://scikit-learn.org/stable/common_pitfalls.html#data-leakage) · [vectorbt signal timing](https://vectorbt.dev/api/portfolio/base/#vectorbt.portfolio.base.Portfolio.from_signals) · [Backtrader broker execution](https://www.backtrader.com/docu/broker/)

## Development

```sh
python -m pip install -e '.[dev]'
pytest -q
ruff check .
backtest-xray scan --strict src
```

Add a minimal leaking script and its nearest causal counterpart when changing a rule. CI also builds a wheel from the source distribution, installs it into a fresh environment, and runs the three demo audits outside the checkout.

[MIT License](LICENSE)
