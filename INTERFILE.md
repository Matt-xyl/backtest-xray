# Follow a timing offset across a file boundary

This branch reads the source of a **selected one-series function** and the explicitly imported sibling modules it uses. It follows literal shifts through straight-line assignments, calls, and arithmetic. It never imports or invokes the supplied Python modules. The original five-rule scanner is unchanged.

Install the project, then run:

```console
python -m backtest_xray.interfile examples/interfile decision leaky
python -m backtest_xray.interfile examples/interfile decision causal
python evaluation/check_interfile.py
```

For the leaky function, the return may read index **t + 1**: the witness goes from `features.py:2 shift(-1)` to `decision.py:6 ahead(...)`. For its twin, the latest source index is **t − 1**. A negative shift is not automatically leakage: the caller must establish that the selected return is used as a decision feature, not a supervised target.

## What the offset means

The input starts at offset 0. A literal shift by k subtracts k from the latest source offset. A sum, difference or product takes the maximum dependency offset of its operands; a scalar constant has no input offset. Function summaries substitute the caller's input offset into the callee. In-range horizon arithmetic assumes ascending, equally indexed observations and the ordinary row-shift convention. It is a structural over-approximation, **not proof of dependence**: multiplying a forward value by zero, for example, can generate a possible-future-read result even when no numerical change survives. Conversely, no-future-reference does not validate data availability, execution prices, fill timing, or performance. Different edge/missing-value behavior is not modeled.

## Deliberate boundaries

One argument; literal numeric constants; shifts; +, −, and ×; straight-line assignments; explicit `from sibling import function [as alias]` and named function calls only. No file is read outside the supplied root. Symlinked module files, dynamic/unresolved calls, unsupported statements, shadowed callable names, import cycles, and exceeded budgets produce an explicit **abstain** (exit 2). A complete structural answer exits 0 regardless of offset. A numeric result is not the exit status. Fixed upper limits: 16 source files, 64 KiB and 1,800 AST nodes per file, 64 inlined calls, 12 levels of call/import depth. Module-level assignments, imports of external packages, nested packages, branches and loops are intentionally outside this small language.

## Four challenge families

The separate [challenge runner](evaluation/check_interfile.py) reports one result per new composition family, not one result per renamed twin: cancellation (0); fork/merge (+3); re-exported helper followed by a lead (−1); unsupported conditional (abstain). Those hand-authored family cases are not a production accuracy estimate or independent review. Run the unit suite separately; it exercises the development twins, invalid inputs, cycle, shadowing and bounds.
