"""Walk statements in order and interpret only the facts needed by the audit."""

from __future__ import annotations

import ast
import operator
from dataclasses import replace

from .evidence import Evidence
from .execution import Execution
from .flow import (
    COST,
    EMPTY,
    FEATURE,
    FILL,
    LABEL,
    METRIC,
    POSITION,
    UNKNOWN,
    State,
    Value,
    argument,
    colnames,
    combine,
    minimum,
    render,
    seed,
)
from .model import FileReport
from .timing import time_call

FRAME_NAMES = {
    "df",
    "data",
    "bars",
    "frame",
    "ohlc",
    "ohlcv",
    "history",
    "prices",
    "quotes",
    "features",
    "dataset",
    "x",
    "x_train",
    "x_test",
    "train",
    "test",
}
MODULES = {"np": "numpy", "pd": "pandas", "bt": "backtrader", "vbt": "vectorbt"}
ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
}
PASSTHROUGH = {
    "astype",
    "copy",
    "dropna",
    "ffill",
    "fillna",
    "rename_axis",
    "sort_index",
    "reset_index",
    "set_index",
    "squeeze",
    "to_numpy",
    "to_frame",
    "clip",
    "abs",
    "round",
    "cumsum",
    "cumprod",
    "cummax",
    "cummin",
    "ravel",
    "reshape",
    "flatten",
    "transform",
    "replace",
    "tz_localize",
    "tz_convert",
}
PREDICATES = {"gt", "lt", "ge", "le", "eq", "ne", "between", "crossed_above", "crossed_below"}


class Analyzer(ast.NodeVisitor):
    def __init__(self, source: str):
        self.evidence = Evidence(source)
        self.execution = Execution()
        self.state = State()
        self.next_frame = 0
        self.guard = EMPTY
        self.strategy = ""
        self.method = ""
        self.expressions = {}

    def frame(self, base=EMPTY, columns=None):
        self.next_frame += 1
        self.state.columns[self.next_frame] = dict(columns or {})
        return replace(base, frame=self.next_frame, data=True)

    def fields(self, base):
        return self.state.columns.get(base.frame, {})

    def whole(self, val):
        cols = self.fields(val)
        if not cols:
            return val
        deps = combine(val, *cols.values())
        return replace(
            val,
            leads=deps.leads,
            stats=deps.stats,
            bins=deps.bins,
            lag=deps.lag,
            runs=deps.runs,
            position=deps.position,
            returns=deps.returns,
            cost=deps.cost,
        )

    def pick(self, base, name):
        default = seed(name)
        val = self.fields(base).get(name, default)
        if default.price and not val.price:
            val = replace(
                val, price=default.price, lag=val.lag if val.lag is not None else default.lag
            )
        return replace(
            val,
            data=True,
            train=base.train or val.train,
            test=base.test or val.test,
            bars=minimum((val.bars, base.bars)),
            unbounded=base.unbounded or val.unbounded,
            bound_site=base.bound_site or val.bound_site,
            window=base.window or val.window,
            bins=val.bins | base.bins,
            leads=val.leads | base.leads,
            stats=val.stats | base.stats,
            runs=val.runs | base.runs,
        )

    def name(self, key):
        if key not in self.state.names:
            val = replace(seed(key), symbol=MODULES.get(key, key))
            if key.lower() in FRAME_NAMES:
                val = self.frame(val)
            self.state.names[key] = val
        return self.state.names[key]

    def literal(self, node, default=UNKNOWN):
        if node is None:
            return default
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return self.state.names.get(node.id, EMPTY).literal
        if isinstance(node, (ast.List, ast.Tuple)):
            return tuple(self.literal(x) for x in node.elts)
        if isinstance(node, ast.UnaryOp):
            n = self.literal(node.operand)
            if type(n) in (int, float):
                if isinstance(node.op, ast.USub):
                    return -n
                if isinstance(node.op, ast.UAdd):
                    return n
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            left, right = self.literal(node.left), self.literal(node.right)
            if isinstance(node.op, ast.Mult) and (left == 0 or right == 0):
                return 0
            if type(left) in (int, float) and type(right) in (int, float):
                try:
                    return ARITHMETIC[type(node.op)](left, right)
                except ArithmeticError:
                    return UNKNOWN
        return UNKNOWN

    def feature(self, node, val):
        val = self.whole(val)
        bad = sorted(col for col, facts in self.fields(val).items() if facts.leads)
        operand = self.expressions.get(node, node)
        if isinstance(operand, ast.Call) and operand.args:
            operand = operand.args[0]
        horizon = max((n for _, n in val.leads), default=1)
        if (
            bad
            and isinstance(operand, ast.Subscript)
            and isinstance(operand.slice, ast.List)
            and all(isinstance(k, str) for k in self.literal(operand.slice))
        ):
            keep = [key for key in self.literal(operand.slice) if key not in bad]
            fix = (
                f"{render(operand.value)}[{keep!r}]"
                if keep
                else f"{render(operand.value)}.drop(columns={bad!r})"
            )
        else:
            fix = (
                f"({render(operand)}).drop(columns={bad!r})"
                if bad
                else f"({render(operand)}).shift({horizon})"
            )
        self.evidence.feature(node, val, fix)

    def offset(self, node):
        if isinstance(node, ast.Name) and node.id in self.state.indexes:
            return 0
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            left, right = self.offset(node.left), self.literal(node.right)
            if left is not None and type(right) is int:
                return left + (right if isinstance(node.op, ast.Add) else -right)
            if isinstance(node.op, ast.Add):
                right, left = self.offset(node.right), self.literal(node.left)
                if right is not None and type(left) is int:
                    return left + right
        return None

    def rows(self, base, row, positional):
        if isinstance(row, ast.Slice):
            start, stop = self.literal(row.lower, 0), self.literal(row.upper)
            step = self.literal(row.step, 1)
            whole_length = isinstance(row.upper, ast.Call) and render(row.upper.func) == "len"
            prefix = (
                row.upper is not None
                and start == 0
                and step == 1
                and not whole_length
                and not (type(stop) is int and stop < 0)
            )
            suffix = (
                row.lower is not None
                and row.upper is None
                and (type(start) is not int or start > 0)
                and step == 1
            )
            bars = base.bars
            if positional and step == 1:
                if type(start) is int and type(stop) is int and 0 <= start <= stop:
                    bars = minimum((bars, stop - start))
                elif type(start) is int and start < 0 and row.upper is None:
                    bars = minimum((bars, -start))
            end_offset = self.offset(row.upper)
            historic = positional and end_offset is not None and end_offset <= 1 and step == 1
            val = replace(
                base, train=base.train or prefix or historic, test=base.test or suffix, bars=bars
            )
            if suffix and val.runs:
                self.execution.evaluate(val)
            return val
        selection = self.value(row)
        if selection.symbol in {"train_index", "test_index"}:
            return replace(
                base, train=selection.symbol == "train_index", test=selection.symbol == "test_index"
            )
        return base

    def indexed(self, node):
        sub = node.value
        if isinstance(sub, ast.Attribute) and sub.attr in {"iloc", "iat", "loc", "at"}:
            base = self.value(sub.value)
            keys = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            row = keys[0]
            positional = sub.attr in {"iloc", "iat"}
            offset = self.offset(row.upper) if isinstance(row, ast.Slice) else self.offset(row)
            if positional and offset is not None and offset > int(isinstance(row, ast.Slice)):
                self.evidence.emit(
                    "future-index",
                    node,
                    "The active loop cursor reads a bar after the decision row.",
                    self.index_repair(node, row, self.cursor(row)),
                )
                base = replace(base, leads=base.leads | {(node, offset)})
            tail = self.literal(row)
            if positional and type(tail) is int and tail < 0 and not base.train:
                self.evidence.tail_reads[node] = (
                    self.index_repair(node, row, self.cursor(row))
                    if self.state.indexes
                    else render(sub.value)
                    if len(keys) == 1
                    else f"{render(sub.value)}.iloc[:, {render(keys[1])}]"
                )
                if self.state.indexes:
                    self.evidence.used_tails.add(node)
                base = replace(base, leads=base.leads | {(node, 1)})
            if (
                positional
                and offset is not None
                and not isinstance(row, ast.Slice)
                and base.lag is not None
            ):
                base = replace(base, lag=base.lag - offset)
            parent = base
            base = self.rows(base, row, positional)
            if base.bars is not None and base.bars != parent.bars:
                base = replace(
                    base,
                    unbounded=parent.unbounded or render(sub.value),
                    bound_site=parent.bound_site or node,
                )
            if len(keys) > 1:
                return self.project(base, keys[1])
            return base
        base = self.value(sub)
        if isinstance(node.slice, ast.Slice):
            sliced = self.rows(base, node.slice, True)
            if sliced.bars is not None and sliced.bars != base.bars:
                sliced = replace(
                    sliced,
                    unbounded=base.unbounded or render(sub),
                    bound_site=base.bound_site or node,
                )
            return sliced
        idx = self.literal(node.slice)
        if self.strategy and base.price and type(idx) is int and base.lag is not None:
            return replace(base, lag=base.lag - idx)
        return self.project(base, node.slice)

    def index_repair(self, node, row, cursor):
        if isinstance(row, ast.Slice):
            sel = ast.Slice(
                lower=row.lower, upper=ast.parse(f"{cursor} + 1", mode="eval").body, step=row.step
            )
        else:
            sel = ast.Name(id=cursor, ctx=ast.Load())
        if isinstance(node.slice, ast.Tuple):
            sel = ast.Tuple(elts=[sel, *node.slice.elts[1:]], ctx=ast.Load())
        return render(ast.Subscript(value=node.value, slice=sel, ctx=ast.Load()))

    def cursor(self, node):
        return next(
            (
                n.id
                for n in ast.walk(node)
                if isinstance(n, ast.Name) and n.id in self.state.indexes
            ),
            sorted(self.state.indexes)[0] if self.state.indexes else "i",
        )

    def project(self, base, selection):
        key = self.value(selection)
        names = colnames(key)
        if names is None:
            return base
        if isinstance(key.literal, str):
            return self.pick(base, names[0])
        return self.frame(base, {k: self.pick(base, k) for k in names})

    def attribute(self, node):
        base = self.value(node.value)
        key = node.attr
        if key in {"vbt", "values", "array", "broker"}:
            return base
        if (
            key in self.fields(base)
            or key.lower() in {"open", "close", "high", "low", "volume", "price"}
            and not base.symbol.startswith(("numpy", "pandas"))
        ):
            return self.pick(base, key)
        if base.frame is not None and key not in {"index", "columns", "shape", "size", "dt"}:
            return self.pick(base, key)
        sym = f"{base.symbol}.{key}" if base.symbol else key
        return replace(base, symbol=sym, literal=UNKNOWN)

    def binary(self, node, left, right, left_node, right_node):
        combined = combine(left, right)
        if isinstance(node.op, ast.Mult):
            run = self.execution.product(self, node, left, right, left_node, right_node)
            if run is not None:
                return run
        if isinstance(node.op, ast.Sub) and left.runs and right.cost and right.literal != 0:
            self.execution.charge(left)
        # close / close.shift(1) is a backward price relative, also used inside log().
        if (
            isinstance(node.op, ast.Div)
            and left.price
            and left.price == right.price
            and left.lag is not None
            and right.lag is not None
            and right.lag > left.lag
        ):
            combined = replace(combined, returns=True)
        return replace(combined, literal=self.literal(node))

    def value(self, node):
        if node is None:
            return EMPTY
        if isinstance(node, ast.Name):
            return self.name(node.id)
        if isinstance(node, ast.Constant):
            return Value(literal=node.value)
        if isinstance(node, ast.Attribute):
            return self.attribute(node)
        if isinstance(node, ast.Subscript):
            return self.indexed(node)
        if isinstance(node, ast.Call):
            return self.call(node)
        if isinstance(node, ast.BinOp):
            return self.binary(
                node, self.value(node.left), self.value(node.right), node.left, node.right
            )
        if isinstance(node, ast.UnaryOp):
            return replace(self.value(node.operand), literal=self.literal(node))
        if isinstance(node, ast.NamedExpr):
            val = self.value(node.value)
            self.store(node.target, val)
            return val
        if isinstance(node, ast.IfExp):
            cond, yes, no = self.value(node.test), self.value(node.body), self.value(node.orelse)
            return replace(
                combine(cond, yes, no),
                fill_risk=cond.lag is not None and cond.lag <= 0 and bool(yes.price or no.price),
            )
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return replace(combine(*(self.value(n) for n in node.elts)), literal=self.literal(node))
        if isinstance(node, ast.Dict):
            columns = {}
            for key, expr in zip(node.keys, node.values, strict=True):
                val = self.value(expr)
                if key is None:
                    columns.update(self.fields(val))
                elif isinstance(self.literal(key), str):
                    columns[self.literal(key)] = val
            return self.frame(Value(symbol="mapping"), columns)
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            prior = self.state
            self.state = self.state.copy()
            for generator in node.generators:
                self.loop_target(generator.target, generator.iter)
                for cond in generator.ifs:
                    self.value(cond)
            val = self.value(node.value if isinstance(node, ast.DictComp) else node.elt)
            self.state = prior
            return val
        if isinstance(node, ast.Compare):
            return replace(
                combine(self.value(node.left), *(self.value(c) for c in node.comparators)),
                position=True,
                returns=False,
            )
        if isinstance(node, ast.Lambda):
            return EMPTY
        return combine(
            *(self.value(x) for x in ast.iter_child_nodes(node) if isinstance(x, ast.expr))
        )

    def call(self, node):
        receiver = node.func.value if isinstance(node.func, ast.Attribute) else None
        fun = self.value(receiver if receiver is not None else node.func)
        if receiver is None:
            qual = fun.symbol
            method = qual.rsplit(".", 1)[-1]
            base = EMPTY
        else:
            method, base = node.func.attr, fun
            qual = f"{base.symbol}.{method}" if base.symbol else method
        if method == "assign" and receiver is not None:
            frame = self.frame(base, self.fields(base))
            for kw in node.keywords:
                if kw.arg is None:
                    self.fields(frame).update(self.fields(self.value(kw.value)))
                    continue
                expr = kw.value
                if isinstance(expr, ast.Lambda) and len(expr.args.args) == 1:
                    param = expr.args.args[0].arg
                    previous = self.state.names.get(param)
                    self.state.names[param] = frame
                    val = self.value(expr.body)
                    if previous is None:
                        del self.state.names[param]
                    else:
                        self.state.names[param] = previous
                    expr = expr.body
                else:
                    val = self.value(expr)
                self.consume(kw.arg, expr, val, column=True)
                self.fields(frame)[kw.arg] = val
            return frame
        args = [self.value(x) for x in node.args]
        kws = {}
        for kw in node.keywords:
            val = self.value(kw.value)
            if kw.arg is None:
                kws.update(self.fields(val))
            else:
                kws[kw.arg] = val
        first = args[0] if args else EMPTY

        result = self.execution.call(self, node, method, base, receiver, args, kws, qual)
        if result is not None:
            return result
        result = time_call(self, node, method, base, receiver, args, kws, qual)
        if result is not None:
            return result

        if qual in {"sklearn.model_selection.TimeSeriesSplit", "TimeSeriesSplit"}:
            return Value(symbol="time_splitter")
        if method == "split" and base.symbol == "time_splitter":
            return Value(symbol="time_folds")
        if method in {"fit", "fit_predict", "predict", "predict_proba", "fit_transform", "score"}:
            predictors = args[0] if args else kws.get("X", EMPTY)
            self.feature(argument(node, "X", 0) or node, predictors)
            self.evidence.label(args[1] if len(args) > 1 else kws.get("y", EMPTY))
            if method == "fit":
                return base
            return replace(self.whole(predictors), frame=None)

        if qual.startswith("pandas.read_") or qual in {"pandas.DataFrame", "DataFrame"}:
            source = args[0] if args else kws.get("data", EMPTY)
            return self.frame(Value(), self.fields(source))
        if qual == "pandas.concat" and args:
            return replace(first, data=True)
        if qual in {"pandas.Series", "Series"}:
            series = combine(*args, *kws.values())
            name = kws.get("name", EMPTY).literal
            meta = seed(name) if isinstance(name, str) else EMPTY
            return replace(series, data=True, price=meta.price, lag=minimum((meta.lag, series.lag)))
        if method == "to_frame":
            name = kws.get("name", first).literal
            return self.frame(
                replace(base, frame=None, price=""),
                {name if isinstance(name, str) else base.price or "value": base},
            )
        if method == "drop":
            cols = self.fields(base).copy()
            axis = self.literal(argument(node, "axis", 1))
            removed = kws.get("columns", first if axis in (1, "columns") else EMPTY)
            for key in colnames(removed) or ():
                cols.pop(key, None)
            return self.frame(base, cols)
        if method == "copy":
            return self.frame(base, self.fields(base)) if base.frame is not None else base
        if qual == "numpy.multiply" and len(args) >= 2:
            run = self.execution.product(self, node, args[0], args[1], node.args[0], node.args[1])
            return run if run is not None else combine(*args)
        if method in {"mul", "multiply"} and args:
            run = self.execution.product(self, node, base, first, receiver, node.args[0])
            return run if run is not None else combine(base, first)
        if method in {"sub", "subtract"} and args:
            if first.cost and first.literal != 0:
                self.execution.charge(base)
            return combine(base, first)
        if method in {"div", "add", "pow"}:
            return combine(base, *args)
        if method in PREDICATES:
            return replace(combine(base, *args), position=True, returns=False)
        if qual == "numpy.where" and len(args) >= 3:
            return replace(
                combine(*args),
                fill_risk=first.lag is not None
                and first.lag <= 0
                and bool(args[1].price or args[2].price),
            )
        if method in {"where", "mask"}:
            return replace(
                combine(base, *args),
                fill_risk=bool(base.price) and first.lag is not None and first.lag <= 0,
            )
        if method == "print" or method in {"describe", "to_string"}:
            self.evidence.report_only.update(combine(base, *args, *kws.values()).stats)
            return EMPTY
        if (
            method in {"buy", "sell", "close", "order_target_size", "order_target_percent"}
            and self.strategy
        ):
            decision = combine(self.guard, *args, *kws.values())
            if decision.lag is not None and decision.lag <= 0:
                self.execution.close_strategies.add(self.strategy)
                if self.method == "next_open":
                    self.evidence.emit(
                        "same-bar",
                        node,
                        "An open-phase order depends on the same bar's close.",
                        "self.data.close[-1]",
                    )
            return EMPTY
        if method in PASSTHROUGH:
            return base
        if (
            method in {"equity", "returns", "value", "stats", "total_return", "get_analysis"}
            and base.runs
        ):
            return replace(base, returns=True)
        if qual.startswith("numpy."):
            return replace(combine(*args, *kws.values()), data=True)
        return EMPTY

    def consume(self, name, node, val, column=False):
        if LABEL.match(name):
            self.evidence.label(self.whole(val))
        elif METRIC.search(name):
            self.evidence.report_only.update(val.stats)
        elif (
            FEATURE.match(name)
            or POSITION.match(name)
            or column
            and (val.stats or val.leads or val.bins)
        ):
            self.feature(node, val)
        if FILL.match(name) and (
            val.fill_risk or val.price and self.guard.lag is not None and self.guard.lag <= 0
        ):
            self.evidence.emit(
                "same-bar",
                node,
                "The close-dependent decision selects an execution price on the same row.",
                self.fill_repair(node),
            )

    def fill_repair(self, target):
        expr = self.expressions.get(target)
        if isinstance(expr, ast.Call) and expr.args:
            mask = expr.args[0]
            args = [
                ast.parse(f"({render(mask)}).shift(1, fill_value=False)", mode="eval").body,
                *expr.args[1:],
            ]
            return render(ast.Call(func=expr.func, args=args, keywords=expr.keywords))
        if isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Tuple):
            mask, *cols = target.slice.elts
            shifted = ast.parse(f"({render(mask)}).shift(1, fill_value=False)", mode="eval").body
            index = ast.Tuple(elts=[shifted, *cols], ctx=ast.Load())
            lhs = ast.Subscript(value=target.value, slice=index, ctx=ast.Store())
            return f"{render(lhs)} = {render(expr, 'fill_price')}"
        return "execution_signal = signal.shift(1, fill_value=False)"

    def store(self, target, val):
        if isinstance(target, ast.Name):
            key = target.id
            self.consume(key, target, val)
            price = seed(key)
            if price.price and val.data and not val.price:
                val = replace(
                    val, price=price.price, lag=val.lag if val.lag is not None else price.lag
                )
            self.state.names[key] = replace(
                val,
                position=val.position or bool(POSITION.match(key)),
                cost=val.cost or bool(COST.search(key)) and val.literal != 0,
            )
            return
        if isinstance(target, (ast.List, ast.Tuple)):
            for part in target.elts:
                self.store(part, val)
            return
        if isinstance(target, ast.Attribute):
            base, key = self.value(target.value), target.attr
        elif isinstance(target, ast.Subscript):
            ref, selection = target.value, target.slice
            if isinstance(ref, ast.Attribute) and ref.attr in {"loc", "at", "iloc", "iat"}:
                if not isinstance(selection, ast.Tuple) or len(selection.elts) < 2:
                    return
                row = self.value(selection.elts[0])
                if val.price and row.lag is not None and row.lag <= 0:
                    val = replace(val, fill_risk=True)
                ref, selection = ref.value, selection.elts[1]
            base, key = self.value(ref), self.literal(selection)
        else:
            return
        if isinstance(key, str):
            self.consume(key, target, val, column=True)
            if base.frame is not None:
                self.state.columns[base.frame][key] = replace(
                    val, position=val.position or bool(POSITION.match(key))
                )

    def visit_Assign(self, node):
        # The four outputs alternate train/test for every input to train_test_split.
        call = node.value
        if isinstance(call, ast.Call) and (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "train_test_split"
            or isinstance(call.func, ast.Name)
            and self.name(call.func.id).symbol.rsplit(".", 1)[-1] == "train_test_split"
        ):
            inputs = [self.value(n) for n in call.args]
            chronological = self.literal(argument(call, "shuffle")) is False
            for target in node.targets:
                if isinstance(target, (ast.Tuple, ast.List)):
                    for i, part in enumerate(target.elts):
                        base = inputs[i // 2] if i // 2 < len(inputs) else EMPTY
                        self.store(
                            part, replace(base, train=i % 2 == 0, test=i % 2 == 1 and chronological)
                        )
            return
        val = self.value(node.value)
        for target in node.targets:
            self.expressions[target] = node.value
            self.store(target, val)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.store(node.target, self.value(node.value))

    def visit_AugAssign(self, node):
        left, right = self.value(node.target), self.value(node.value)
        val = self.binary(node, left, right, node.target, node.value)
        self.store(node.target, val)

    def visit_Expr(self, node):
        self.value(node.value)

    def visit_Return(self, node):
        self.value(node.value)

    def visit_Import(self, node):
        for alias in node.names:
            key = alias.asname or alias.name.split(".")[0]
            self.state.names[key] = Value(symbol=alias.name if alias.asname else key)

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.state.names[alias.asname or alias.name] = Value(
                symbol=f"{node.module}.{alias.name}"
            )

    def visit_FunctionDef(self, node):
        self.state.names[node.name] = Value(symbol=node.name)
        prior, guard, method = self.state, self.guard, self.method
        self.state, self.guard, self.method = prior.copy(), EMPTY, node.name
        for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            self.state.names.pop(arg.arg, None)
            self.name(arg.arg)
        self.block(node.body)
        self.state, self.guard, self.method = prior, guard, method

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.state.names[node.name] = Value(symbol=node.name)
        prior, strategy = self.state, self.strategy
        bases = [self.value(b).symbol for b in node.bases]
        self.strategy = (
            node.name if any(b in {"backtrader.Strategy", "Strategy"} for b in bases) else ""
        )
        self.state = prior.copy()
        self.block(node.body)
        self.state, self.strategy = prior, strategy

    def visit_If(self, node):
        pred = self.value(node.test)
        before, guard = self.state.copy(), self.guard
        self.guard = combine(guard, pred)
        self.block(node.body)
        yes, self.state = self.state, before
        self.block(node.orelse)
        self.state.merge(yes)
        self.guard = guard

    def loop_target(self, target, iterable):
        stream = self.value(iterable)
        if (
            stream.symbol == "time_folds"
            and isinstance(target, (ast.Tuple, ast.List))
            and len(target.elts) == 2
        ):
            self.store(target.elts[0], Value(symbol="train_index"))
            self.store(target.elts[1], Value(symbol="test_index"))
        elif isinstance(target, ast.Name):
            self.state.indexes.add(target.id)
            self.store(target, EMPTY)
        elif (
            isinstance(target, (ast.Tuple, ast.List))
            and target.elts
            and isinstance(target.elts[0], ast.Name)
        ):
            self.state.indexes.add(target.elts[0].id)
            self.store(target, EMPTY)

    def visit_For(self, node):
        previous = self.state.indexes.copy()
        self.loop_target(node.target, node.iter)
        self.block(node.body)
        self.state.indexes = previous
        self.block(node.orelse)

    visit_AsyncFor = visit_For

    def visit_While(self, node):
        self.value(node.test)
        previous = self.state.indexes.copy()
        if isinstance(node.test, ast.Compare) and isinstance(node.test.left, ast.Name):
            self.state.indexes.add(node.test.left.id)
        self.block(node.body)
        self.state.indexes = previous
        self.block(node.orelse)

    def block(self, statements):
        for statement in statements:
            self.visit(statement)


def audit_source(source: str, path: str = "<string>") -> FileReport:
    """Audit one Python source string. Invalid Python raises SyntaxError."""
    tree = ast.parse(source, filename=path)
    analyzer = Analyzer(source)
    analyzer.visit(tree)
    analyzer.execution.finish(analyzer.evidence)
    return analyzer.evidence.finish(path)
