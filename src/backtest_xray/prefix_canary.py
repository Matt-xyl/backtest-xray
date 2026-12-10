"""Probe an inert expression pipeline for dependence on later numerical inputs."""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

TRANSFORMS = {"lag", "lead", "delta", "trailing_mean", "above"}


def validate(spec):
    if not isinstance(spec, dict) or set(spec) != {"prices", "feature", "label"}:
        raise ValueError("expected exactly prices, feature, label")
    prices = spec["prices"]
    if not isinstance(prices, list) or not 3 <= len(prices) <= 96:
        raise ValueError("supply 3 to 96 integer observations")
    if any(type(p) is not int or abs(p) > 10**6 for p in prices):
        raise ValueError("use integers in [-1000000,1000000]")
    for name in ("feature", "label"):
        ops = spec[name]
        if not isinstance(ops, list) or len(ops) > 12:
            raise ValueError(f"{name} must be a list of at most 12 operators")
        for op in ops:
            if (
                not isinstance(op, list)
                or len(op) != 2
                or not isinstance(op[0], str)
                or op[0] not in TRANSFORMS
                or type(op[1]) is not int
            ):
                raise ValueError("operators are [name, integer] pairs from the closed vocabulary")
            if op[0] == "above" and abs(op[1]) > 10**6:
                raise ValueError("threshold out of bounds")
            if op[0] != "above" and not 1 <= op[1] <= 96:
                raise ValueError("period must be in [1,96]")


def evaluate(prices, ops):
    values = list(map(Fraction, prices))
    n = len(values)
    for kind, p in ops:
        if kind in ("lag", "lead"):
            k = p if kind == "lead" else -p
            values = [values[i + k] if 0 <= i + k < n else None for i in range(n)]
        elif kind == "delta":
            values = [
                (
                    x - values[i - p]
                    if i >= p and x is not None and values[i - p] is not None
                    else None
                )
                for i, x in enumerate(values)
            ]
        elif kind == "trailing_mean":
            nxt = []
            for i in range(n):
                window = values[max(0, i + 1 - p) : i + 1]
                nxt.append(sum(window) / p if len(window) == p and None not in window else None)
            values = nxt
        elif kind == "above":
            values = [None if x is None else Fraction(x > p) for x in values]
        else:
            raise ValueError("unknown operator")
    return values


def probe(prices, ops):
    reference = evaluate(prices, ops)
    probes = 0
    first = None
    comparisons = 0
    for j in range(1, len(prices)):
        for bump in (-1, 1):
            changed = prices.copy()
            changed[j] += bump
            trial = evaluate(changed, ops)
            probes += 1
            for i in range(j):
                a, b = reference[i], trial[i]
                comparisons += 1
                if a != b and first is None:
                    first = {
                        "input_row": j,
                        "input_delta": bump,
                        "earlier_output_row": i,
                        "original": str(a) if a is not None else None,
                        "after": str(b) if b is not None else None,
                    }
    observed = {v for v in reference[:-1] if v is not None}
    if first is not None:
        result = "future_dependence_observed"
    elif len(observed) < 2:
        result = "inconclusive"
    else:
        result = "no_witness_in_tested_probes"
    return {
        "result": result,
        "first_witness": first,
        "perturbed_series": probes,
        "earlier_row_comparisons": comparisons,
    }


def classify(spec):
    validate(spec)
    feature = probe(spec["prices"], spec["feature"])
    label = probe(spec["prices"], spec["label"])
    return {
        "feature": feature,
        "downstream_label_only": label,
        "row_indexing": "zero-based",
        "feature_verdict": feature["result"],
    }


def parse_json(blob):
    def pairs(seq):
        d = {}
        for k, v in seq:
            if k in d:
                raise ValueError(f"duplicate input key: {k}")
            d[k] = v
        return d

    return json.loads(blob, object_pairs_hook=pairs)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spec", type=Path, help="local JSON; never a Python expression or module")
    args = p.parse_args(argv)
    try:
        if not args.spec.is_file():
            raise ValueError("supply a regular JSON file")
        with args.spec.open("rb") as stream:
            blob = stream.read(32769)
        if len(blob) > 32768:
            raise ValueError("spec is larger than 32 KiB")
        result = classify(parse_json(blob.decode("utf-8-sig")))
    except (OSError, UnicodeError, ValueError, RecursionError) as exc:
        p.exit(2, f"Input error: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
