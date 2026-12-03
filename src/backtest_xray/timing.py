"""Rules for feature construction, aggregation and bar availability."""

from __future__ import annotations

import ast
from dataclasses import replace

from .evidence import Note
from .flow import EMPTY, UNKNOWN, Value, argument, positive_end_label, render, scalar

REDUCTIONS = {
    "min",
    "max",
    "mean",
    "std",
    "rank",
    "quantile",
    "median",
    "percentile",
    "nanmean",
    "nanstd",
    "nanquantile",
}
SCALERS = {
    "StandardScaler",
    "RobustScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "QuantileTransformer",
    "PowerTransformer",
}
AGGREGATES = REDUCTIONS | {"last", "first", "sum", "agg", "aggregate", "ohlc", "count"}
BIN_AGGREGATES = {"apply", "prod", "size", "var", "sem", "nunique"}


def revised_call(node, keyword, expression, position=None):
    """Keep the user's other arguments when changing one part of a call."""
    value = ast.parse(expression, mode="eval").body
    args = list(node.args)
    kws = list(node.keywords)
    for i, kw in enumerate(kws):
        if kw.arg == keyword:
            kws[i] = ast.keyword(arg=keyword, value=value)
            break
    else:
        if position is not None and len(args) > position:
            args[position] = value
        else:
            kws.append(ast.keyword(arg=keyword, value=value))
    return ast.unparse(ast.Call(func=node.func, args=args, keywords=kws))


def shift_unit(a, node):
    if not isinstance(node, ast.Call):
        return None
    method = node.func.attr if isinstance(node.func, ast.Attribute) else ""
    position = 1 if method == "shift" else None
    return a.literal(argument(node, "freq", position), None)


def time_call(a, node, method, base, receiver, args, kws, qual):
    """Return None to delegate calls outside this rule family."""
    ev = a.evidence
    source = render(receiver, "series")
    literal = a.literal

    if method in {"shift", "fshift", "pct_change", "diff"}:
        difference = method in {"diff", "pct_change"}
        periods = argument(node, "periods", 0) or argument(node, "n")
        n = literal(periods, 1)
        axis_pos = {"diff": 1, "shift": 2}.get(method)
        axis = literal(argument(node, "axis", axis_pos))
        if axis in (1, "columns"):
            return base
        freq = shift_unit(a, node)
        if type(n) is not int:
            return replace(base, lag=None, delay=0)
        if difference:
            base = replace(base, data=True, returns=True, price="", frame=None, position=False)
            if n >= 0:
                return base  # The difference also depends on the current observation.
        delay = base.delay if freq is not UNKNOWN and base.delay_freq == freq else 0
        lag = base.lag + n if base.lag is not None and freq is None else None
        kept = set()
        for site, lead in base.leads:
            # A positional lag cannot cancel a calendar offset on an irregular index.
            remaining = lead - n if freq is not UNKNOWN and freq == shift_unit(a, site) else lead
            if remaining > 0:
                kept.add((site, remaining))
            else:
                ev.label_only.add(site)
        if n < 0 and -n > delay:
            amount = -n - delay
            ev.shifts[node] = Note(
                f"The {method} operation uses an observation {amount} period(s) ahead.",
                revised_call(node, "n" if method == "fshift" else "periods", str(-n), 0),
            )
            kept.add((node, amount))
        if n > 0 and freq is None:
            ev.closed_bins.update(base.bins)
        return replace(
            base,
            lag=lag,
            delay=max(0, delay + n),
            delay_freq=freq,
            leads=frozenset(kept),
            bins=frozenset() if n > 0 and freq is None else base.bins,
        )

    if method in {"rolling", "expanding", "ewm"}:
        if method == "rolling" and literal(argument(node, "center", 2)) is True:
            width = literal(argument(node, "window", 0))
            if width not in (1, 2):
                ev.emit(
                    "centered-window",
                    node,
                    "The window extends beyond its output timestamp.",
                    revised_call(node, "center", "False", 2),
                )
        return replace(base, window="history", data=True)

    if method == "groupby":
        by = literal(argument(node, "by", 0))
        keys = by if isinstance(by, tuple) else (by,)
        by_index = render(argument(node, "by", 0))
        time_keys = {"date", "time", "timestamp", "datetime", "bar_time", "trading_date"}
        cross = any(isinstance(k, str) and k.lower() in time_keys for k in keys)
        cross |= by_index.endswith(".index")
        return replace(base, window="cross" if cross else "group", data=True)

    if method == "resample":
        label = literal(argument(node, "label"), None)
        freq = literal(argument(node, "rule", 0))
        if label == "right" or label is None and positive_end_label(freq):
            return replace(base, window="bin", data=True)
        return replace(base, window="bin", bins=base.bins | {node}, data=True)

    if method in {"bfill", "backfill", "fillna", "reindex", "asfreq"}:
        backward = method in {"bfill", "backfill"} or literal(argument(node, "method")) in (
            "backfill",
            "bfill",
        )
        if backward and literal(
            argument(node, "axis", 0 if method in {"bfill", "backfill"} else None)
        ) not in (1, "columns"):
            repair = (
                f"{source}.ffill()"
                if method in {"bfill", "backfill", "fillna"}
                else revised_call(node, "method", repr("ffill"))
            )
            ev.emit("backfill", node, "A later observation fills an earlier missing value.", repair)
        if method == "asfreq" and base.window == "bin":
            return replace(base, window="", bins=frozenset())
        if method == "reindex":
            # Once broadcast to a finer index, one subsequent shift is no longer a bin delay.
            ev.used_bins.update(base.bins)
        return base

    if method == "ffill" and base.window == "bin":
        return replace(base, window="", bins=frozenset())

    if method in SCALERS and (qual.startswith("sklearn.") or qual == method):
        return Value(symbol="scaler")
    if method in {"fit", "fit_transform", "partial_fit"} and base.symbol == "scaler":
        data = args[0] if args else kws.get("X", EMPTY)
        if not data.train:
            operand = render(argument(node, "X", 0), "X")
            cut = next((key for key in ("split", "cut", "train_end") if key in a.state.names), None)
            train = f"{operand}.iloc[:{cut}]" if cut and data.frame is not None else "X_train"
            fix = (
                f"{source}.fit({train}).transform({operand})"
                if method == "fit_transform"
                else f"{source}.{method}({train})"
            )
            ev.emit(
                "global-fit",
                node,
                "The fitted transformer has no visible training-only input.",
                fix,
            )
        a.feature(node, data)
        return Value(symbol="scaler") if method != "fit_transform" else data

    np_op = qual.startswith("numpy.") and method in REDUCTIONS
    group_transform = (
        method == "transform"
        and base.window in {"group", "cross"}
        and args
        and args[0].literal in REDUCTIONS
    )
    if method in AGGREGATES or group_transform or base.window == "bin" and method in BIN_AGGREGATES:
        if base.window == "bin":
            for site in base.bins:
                ev.resamples[site] = Note(
                    "The aggregate can expose values before the bin closes.",
                    revised_call(site, "label", repr("right")),
                )
        obj = args[0] if np_op and args else base
        stat = args[0].literal if group_transform else method
        axis_pos = (
            2 if np_op and method in {"percentile", "quantile", "nanquantile"} else int(np_op)
        )
        if not np_op and method == "quantile":
            axis_pos = 1
        axis = literal(argument(node, "axis", axis_pos))
        if (
            stat in REDUCTIONS
            and (obj.data or np_op)
            and not obj.train
            and obj.window not in {"history", "cross", "bin"}
            and axis not in (1, "columns")
        ):
            observed = render(node.args[0]) if np_op and node.args else source
            if method == "rank":
                pct = render(argument(node, "pct"), "False")
                repair = f"{observed}.expanding().rank(pct={pct})"
            elif method in {"quantile", "nanquantile", "percentile"}:
                q_index = 1 if np_op else 0
                q = render(argument(node, "q", q_index), "0.5")
                if method == "percentile":
                    q = f"({q}) / 100"
                repair = (
                    f"{observed}.expanding().quantile({q})"
                    if not np_op
                    else f"pd.Series({observed}).expanding().quantile({q})"
                )
            elif np_op:
                repair = f"pd.Series({observed}).expanding().{stat.removeprefix('nan')}()"
            elif group_transform:
                repair = f"{source}.transform(lambda s: s.expanding().{stat}())"
            else:
                repair = f"{observed}.expanding().{stat}()"
            ev.reductions[node] = Note(
                f"{stat} can use later rows to set an earlier value.", repair
            )
            if obj.returns or obj.runs:
                ev.report_only.add(node)
            return replace(
                obj, stats=obj.stats | {node}, window="", frame=None, price="", position=False
            )
        return replace(obj, window="", price="", position=False)

    if method in {"head", "tail"}:
        n = scalar(args[0] if args else kws.get("n", Value(literal=5)))
        if type(n) is int and n >= 0:
            n = min(n, base.bars) if base.bars is not None else n
            return replace(
                base,
                bars=n,
                unbounded=base.unbounded or source,
                bound_site=base.bound_site or node,
                train=base.train or method == "head",
            )
        return base
    return None
