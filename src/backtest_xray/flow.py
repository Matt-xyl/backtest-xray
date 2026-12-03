"""Abstract values for a single-file, forward pass over Python source."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, replace
from typing import Any

UNKNOWN = object()
LABEL = re.compile(
    r"^(?:y(?:_|$)|label|target|outcome|(?:fwd|forward|future|next|lead)_(?:ret|close|price|direction))",
    re.I,
)
FEATURE = re.compile(
    r"^(?:x|features?|predictors?|signals?|entries|exits|positions?|weights?|alpha|factors?|"
    r"scores?|zscore|z_score|z)(?:_|$)",
    re.I,
)
POSITION = re.compile(
    r"^(?:signals?|entries|exits?|positions?|holdings?|weights?|allocation|exposure|longs?|shorts?|orders?)(?:_|$)",
    re.I,
)
FILL = re.compile(r"^(?:(?:fill|entry|exit|execution|trade|executed|buy|sell)(?:_price|_px)?|fills)$", re.I)
METRIC = re.compile(
    r"(?:sharpe|sortino|drawdown|performance|summary|report|accuracy|win_rate|stats$)", re.I
)
COST = re.compile(r"(?:^|_)(?:fees?|commissions?|slippage|spread|costs?|bps)(?:_|$)", re.I)


@dataclass(frozen=True)
class Value:
    data: bool = False
    train: bool = False
    test: bool = False
    bars: int | None = None
    bound_site: ast.AST | None = None
    unbounded: str = ""  # Source expression before a visible row limit.
    lag: int | None = None  # Youngest close dependency in bars; zero means this close.
    delay: int = 0  # Guaranteed shift-only delay in units of delay_freq.
    delay_freq: str | None = None
    price: str = ""
    position: bool = False
    returns: bool = False
    cost: bool = False
    fill_risk: bool = False
    leads: frozenset[tuple[ast.AST, int]] = frozenset()
    stats: frozenset[ast.AST] = frozenset()
    bins: frozenset[ast.AST] = frozenset()
    runs: frozenset[ast.AST] = frozenset()
    frame: int | None = None
    window: str = ""
    symbol: str = ""
    engine: int | None = None
    literal: Any = UNKNOWN


EMPTY = Value()


def minimum(values):
    return min((n for n in values if n is not None), default=None)


def combine(*parts: Value) -> Value:
    """Union dependencies, without inventing a training boundary for a mixed expression."""
    streams = [p for p in parts if p.data]
    bound = min((p for p in parts if p.bars is not None), key=lambda p: p.bars, default=EMPTY)
    return Value(
        data=bool(streams),
        train=bool(streams) and all(p.train for p in streams),
        test=any(p.test for p in streams),
        bars=bound.bars,
        bound_site=bound.bound_site,
        unbounded=bound.unbounded,
        lag=minimum(p.lag for p in parts),
        position=any(p.position for p in parts),
        returns=any(p.returns for p in parts),
        cost=any(p.cost for p in parts),
        fill_risk=any(p.fill_risk for p in parts),
        leads=frozenset().union(*(p.leads for p in parts)),
        stats=frozenset().union(*(p.stats for p in parts)),
        bins=frozenset().union(*(p.bins for p in parts)),
        runs=frozenset().union(*(p.runs for p in parts)),
    )


def joined(a: Value, b: Value) -> Value:
    if a == b:
        return a
    merged = combine(a, b)
    return replace(
        merged,
        train=a.train and b.train,
        test=a.test and b.test,
        symbol=a.symbol if a.symbol == b.symbol else "",
        frame=a.frame if a.frame == b.frame else None,
        engine=a.engine if a.engine == b.engine else None,
        price=a.price if a.price == b.price else "",
    )


def seed(name: str) -> Value:
    """Conventions apply only to unknown inputs. Observed assignments supersede them."""
    n = name.lower()
    if n in {"close", "adj_close", "adj close", "closing_price"}:
        return Value(data=True, price="close", lag=0)
    if n in {"open", "high", "low", "price", "volume", "bid", "ask"}:
        return Value(data=True, price=n)
    if COST.search(n):
        return Value(cost=True)
    if POSITION.match(n):
        return Value(data=True, position=True)
    if n in {"ret", "rets", "returns", "asset_returns", "daily_returns", "market_returns"}:
        return Value(data=True, returns=True)
    train = n in {"train", "training"} or n.endswith("_train") or n.startswith("train_")
    test = n in {"test", "holdout", "oos", "validation"} or n.endswith(("_test", "_oos"))
    data = n in {
        "s",
        "x",
        "y",
        "series",
        "arr",
        "array",
        "df",
        "data",
        "frame",
        "bars",
        "ohlc",
        "ohlcv",
        "history",
        "prices",
        "quotes",
        "features",
        "dataset",
        "samples",
    }
    return Value(data=data or train or test, train=train, test=test)


def argument(call: ast.Call, name: str, position: int | None = None) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    if position is not None and len(call.args) > position:
        return call.args[position]
    return None


def render(node: ast.AST | None, default: str = "") -> str:
    return ast.unparse(node) if node is not None else default


def scalar(value: Value) -> int | float | None:
    n = value.literal
    return n if type(n) in (int, float) else None


def colnames(value: Value) -> tuple[str, ...] | None:
    obj = value.literal
    if isinstance(obj, str):
        return (obj,)
    if isinstance(obj, tuple) and all(isinstance(x, str) for x in obj):
        return obj
    return None


def positive_end_label(frequency: object) -> bool:
    """Pandas labels these calendar-end offsets on the right by default."""
    if not isinstance(frequency, str):
        return False
    return bool(
        re.fullmatch(r"\d*(?:W|M|ME|BME?|CBME?|Q|QE|BQE?|Y|YE|A|BYE?|BA)(?:-[A-Z]{3})?", frequency)
    )


class State:
    def __init__(self):
        self.names: dict[str, Value] = {}
        self.columns: dict[int, dict[str, Value]] = {}
        self.indexes: set[str] = set()

    def copy(self) -> State:
        other = State()
        other.names = self.names.copy()
        other.columns = {key: cols.copy() for key, cols in self.columns.items()}
        other.indexes = self.indexes.copy()
        return other

    def merge(self, other: State) -> None:
        for key in self.names.keys() | other.names.keys():
            self.names[key] = joined(self.names.get(key, EMPTY), other.names.get(key, EMPTY))
        for key, cols in other.columns.items():
            if key not in self.columns:
                self.columns[key] = cols.copy()
            else:
                current = self.columns[key]
                for col, val in cols.items():
                    current[col] = joined(current[col], val) if col in current else val
