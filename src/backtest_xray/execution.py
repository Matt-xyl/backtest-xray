"""Execution, transaction-cost and evaluation rules at actual simulation sinks."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field, replace

from .flow import EMPTY, UNKNOWN, Value, argument, combine, render
from .model import SAMPLE_LIMIT

COST_FIELDS = {"fees", "fixed_fees", "commission", "commissions", "slippage", "spread"}


@dataclass
class Run:
    node: ast.AST
    data: Value
    friction: str = ""
    fix: str = ""
    evaluated: bool = False
    holdout_fix: str = ""


@dataclass
class Broker:
    costs: dict[str, Value] = field(default_factory=dict)
    coc: bool = False
    strategies: set[str] = field(default_factory=set)
    feed: Value = EMPTY


def friction(costs: dict[str, Value], expanded: bool = False) -> str:
    costs = {k: v for k, v in costs.items() if v.literal is not None}
    zero = sorted(k for k, v in costs.items() if v.literal is not UNKNOWN and v.literal == 0)
    if zero and len(zero) == len(costs) and not expanded:
        return "Explicit zero for " + ", ".join(zero) + "."
    if not costs and not expanded:
        return "No commission, slippage or spread is visible at this simulation."
    return ""


class Execution:
    def __init__(self):
        self.runs: dict[ast.AST, Run] = {}
        self.brokers: dict[int, Broker] = {}
        self.close_strategies: set[str] = set()

    def run(self, node, data, reason, repair, holdout_fix=None):
        if holdout_fix is None:
            holdout_fix = (
                f"holdout_returns = ({render(node)}).iloc[lambda s: slice(len(s) * 4 // 5, None)]"
            )
        self.runs[node] = Run(
            node, data, reason, repair, evaluated=data.test, holdout_fix=holdout_fix
        )
        return replace(data, runs=frozenset({node}), returns=True, position=False, price="")

    def evaluate(self, val: Value):
        for site in val.runs:
            self.runs[site].evaluated = True

    def charge(self, gross: Value):
        for site in gross.runs:
            self.runs[site].friction = ""

    def product(self, a, node, left, right, left_node, right_node):
        if left.returns and right.position and not right.returns:
            exposure, operand = right, right_node
        elif right.returns and left.position and not left.returns:
            exposure, operand = left, left_node
        else:
            return None
        a.feature(operand, exposure)
        if exposure.lag is not None and exposure.lag <= 0:
            name = render(operand)
            a.evidence.emit(
                "same-bar",
                node,
                "This close sets exposure to a return interval that already ended.",
                f"({name}).shift(1, fill_value=0) * ({render(left_node if operand is right_node else right_node)})",
            )
        weight = f"({render(operand)}).astype(float).fillna(0)"
        asset = render(left_node if operand is right_node else right_node)
        data = combine(left, right)
        return self.run(
            node,
            data,
            "The position earns gross returns without a visible cost deduction.",
            f"net_returns = pd.concat([({asset}).iloc[:1].fillna(0), ({asset}).iloc[1:]]) * {weight} -"
            f" ({weight} - {weight}.shift(1, fill_value=0)).abs() * one_way_cost_rate",
        )

    def call(self, a, node, method, base, receiver, args, kws, qual):
        if qual in {"backtrader.Cerebro", "Cerebro"}:
            identity = id(node)
            self.brokers[identity] = Broker()
            return Value(symbol="cerebro", engine=identity)
        if qual.startswith("backtrader.feeds.") and "dataname" in kws:
            return kws["dataname"]
        if base.engine is not None and base.engine in self.brokers:
            broker = self.brokers[base.engine]
            if method in {"setcommission", "set_slippage_perc", "set_slippage_fixed"}:
                key = {
                    "setcommission": "commission",
                    "set_slippage_perc": "perc",
                    "set_slippage_fixed": "fixed",
                }[method]
                value = kws.get(key, args[0] if args else Value(literal=0))
                broker.costs["commission" if method == "setcommission" else "slippage"] = value
            elif method == "set_coc":
                broker.coc = (args[0] if args else kws.get("coc", EMPTY)).literal is True
            elif method == "addstrategy" and args:
                broker.strategies.add(args[0].symbol)
            elif method == "adddata" and args:
                broker.feed = combine(broker.feed, args[0])
            elif method == "run":
                if broker.coc and broker.strategies & self.close_strategies:
                    a.evidence.emit(
                        "same-bar",
                        node,
                        "This broker fills close-derived market orders at the just-observed close.",
                        f"{render(receiver)}.broker.set_coc(False)",
                    )
                return self.run(
                    node,
                    broker.feed,
                    friction(broker.costs),
                    f"{render(receiver)}.broker.setcommission(commission=commission_rate)",
                    f"{render(receiver)}.datas[0].p.fromdate = holdout_start",
                )
            else:
                return None
            return EMPTY

        vector = qual in {
            "vectorbt.Portfolio.from_signals",
            "vectorbt.Portfolio.from_orders",
            "Portfolio.from_signals",
            "Portfolio.from_orders",
        }
        backtest = qual in {"backtesting.Backtest", "Backtest"}
        if vector or backtest:
            price = args[0] if args else kws.get("close" if vector else "data", EMPTY)
            if vector:
                if method == "from_orders":
                    signals = [("size", 1)]
                else:
                    signals = [
                        ("entries", 1),
                        ("exits", 2),
                        ("short_entries", 3),
                        ("short_exits", 4),
                    ]
                for key, index in signals:
                    operand = argument(node, key, index)
                    signal = kws.get(key, args[index] if index < len(args) else EMPTY)
                    if operand is None:
                        continue
                    a.feature(operand, signal)
                    if signal.lag is not None and signal.lag <= 0:
                        a.evidence.emit(
                            "same-bar",
                            operand,
                            f"{key} uses this bar's close and is actionable on this same row.",
                            f"({render(operand)}).shift(1, fill_value={'0' if key == 'size' else 'False'})",
                        )
            params = {key: val for key, val in kws.items() if key in COST_FIELDS}
            if vector:
                fee_index = 10 if method == "from_signals" else 5
                for i, key in enumerate(("fees", "fixed_fees", "slippage"), fee_index):
                    if i < len(args):
                        params[key] = args[i]
            expanded = any(
                kw.arg is None
                and not isinstance(kw.value, ast.Dict)
                and not (
                    isinstance(kw.value, ast.Name)
                    and a.state.names.get(kw.value.id, EMPTY).symbol == "mapping"
                )
                and a.literal(kw.value) is UNKNOWN
                for kw in node.keywords
            )
            call_args = list(node.args)
            keywords = list(node.keywords)
            replacements = (
                {"fees": "commission_rate", "slippage": "slippage_rate"}
                if vector
                else {"commission": "commission_rate"}
            )
            for key, name in replacements.items():
                index = fee_index + (2 if key == "slippage" else 0) if vector else len(call_args)
                replacement = ast.Name(id=name, ctx=ast.Load())
                if index < len(call_args):
                    call_args[index] = replacement
                else:
                    keywords = [k for k in keywords if k.arg != key]
                    keywords.append(ast.keyword(arg=key, value=replacement))
            if any(kw.arg is None for kw in keywords):
                # Merge unpacked options before overrides to avoid duplicate runtime keywords.
                items = ast.Dict(
                    keys=[ast.Constant(k.arg) if k.arg else None for k in keywords],
                    values=[k.value for k in keywords],
                )
                keywords = [ast.keyword(arg=None, value=items)]
            fix = render(ast.Call(func=node.func, args=call_args, keywords=keywords))
            if vector:
                bars = render(argument(node, "close", 0), "close")
                holdout = (
                    f"holdout_returns = ({render(node)}).returns().iloc[len({bars}) * 4 // 5:]"
                )
            else:
                data_node = argument(node, "data", 0)
                source = render(data_node, "data")
                subset = ast.parse(f"({source}).iloc[len({source}) * 4 // 5:]", mode="eval").body
                holdout_args = [subset if arg is data_node else arg for arg in node.args]
                holdout_kwargs = [
                    ast.keyword(arg=k.arg, value=subset if k.arg == "data" else k.value)
                    for k in node.keywords
                ]
                held_out_call = ast.Call(func=node.func, args=holdout_args, keywords=holdout_kwargs)
                holdout = f"holdout_stats = {render(held_out_call)}.run()"
            return self.run(node, price, friction(params, expanded), fix, holdout)
        return None

    def finish(self, ev):
        for run in self.runs.values():
            if run.friction:
                ev.emit("costs", run.node, run.friction, run.fix)
            if run.data.bars is not None and run.data.bars < SAMPLE_LIMIT:
                ev.emit(
                    "sample-size",
                    run.data.bound_site or run.node,
                    f"The simulation on line {run.node.lineno} receives at most {run.data.bars} bars (review threshold: {SAMPLE_LIMIT}).",
                    run.data.unbounded or "full_price_history.loc[evaluation_start:evaluation_end]",
                )
            if not run.evaluated:
                ev.emit(
                    "holdout",
                    run.node,
                    "No later, held-out time segment reaches this simulation or its evaluation.",
                    run.holdout_fix,
                )
