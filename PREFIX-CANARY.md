# Can a later price change an earlier feature?

The prefix canary reruns a **closed numerical pipeline** after replacing just one later observation. This is a different experiment from the original static scanner: the only input program is a bounded list of allowed operators, not a Python file, import, callable, or string expression.

```console
python -m backtest_xray.prefix_canary examples/canary/causal.json
python -m backtest_xray.prefix_canary examples/canary/leaky.json
python -m backtest_xray.prefix_canary examples/canary/label-only.json
python -m backtest_xray.prefix_canary examples/canary/inconclusive.json
```

| Case (five bars) | Feature result | What happened |
|---|---|---|
| Trailing mean, then lag | No witness | Changing a later observation never changed an earlier output in 20 paired comparisons. |
| One-row lead | Future dependence observed | Decreasing row 1 from 105 to 104 changed the feature on row 0 from 105 to 104. Rows are zero-based. |
| Prior change as feature, lead as label | No feature witness | The downstream label changed. It is deliberately not fed back into the feature. |
| Lead above a threshold of 900 | Inconclusive | Earlier observed feature values were constant: these prices and perturbations did not exercise the threshold. |

## Exactly what was tested

For each position j = 1, …, n − 1, apply +1 and −1 separately and compare all outputs at positions i < j with the unmodified reference. A single changed earlier value is a witness for this particular composition and input. There are **2(n−1) perturbations and n(n−1) earlier-row comparisons per role**. All arithmetic is rational, so no tolerance masks a small change. Endpoints without needed data are missing, not zero. A label is probed separately and never determines the feature verdict.

No observed difference is **not a proof of causality**. The finite probe set misses one-sided, larger, or interacting changes. A flat or insufficiently observed reference prefix is marked inconclusive when the finite probes find no witness; other nonlinear false negatives may not be distinguishable. Nothing measures strategy profitability, detects a leak in arbitrary code, or certifies an unseen sample.

## Input contract

A JSON object has exactly three keys: `prices` (3–96 integers in [−1,000,000, 1,000,000]), `feature`, and `label`. A pipeline is an array of at most 12 pairs. For example, `[["lag",1],["trailing_mean",2]]` means first take the previous value, then the average of the latest two available lagged values. An empty pipeline returns the input. `lag` and `lead` use literal row counts; `delta` subtracts a prior value; `trailing_mean` requires a full window; `above` yields 1 for strictly above its threshold, 0 otherwise. Periods are 1–96; thresholds are integers in [−1,000,000, 1,000,000]. Files over 32 KiB, unknown operators, extra/duplicate keys and invalid periods are rejected. No external data or third-party model is consulted.

Install the package and run `python -m pytest -q` to check the algorithm and the four public fixtures. A completed experiment exits 0 (including a dependence witness); rejected input exits 2.
