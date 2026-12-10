"""Read-only timing summaries for small straight-line functions in adjacent .py files."""

from __future__ import annotations

import argparse
import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path

NAME = re.compile(r"[A-Za-z_]\w*\Z", re.ASCII)
MAX_BYTES, MAX_MODULES, MAX_NODES, MAX_CALLS, MAX_DEPTH = 65536, 16, 1800, 64, 12


class Unknown(ValueError):
    """The input is outside the accepted source language."""


@dataclass(frozen=True)
class Term:
    offset: int | None  # None means a literal constant, not uncertainty.
    trace: tuple[str, ...] = ()


def later(a, b):
    if a.offset is None:
        return b
    if b.offset is None or a.offset >= b.offset:
        return a
    return b


def integer(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -integer(node.operand)
    raise Unknown("shift period must be a literal integer")


class Summary:
    def __init__(self, root):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise Unknown("root is not a directory")
        self.cache = {}
        self.calls = 0

    def load(self, name):
        if not NAME.fullmatch(name):
            raise Unknown("only flat, named modules inside the selected root are accepted")
        if name in self.cache:
            return self.cache[name]
        if len(self.cache) >= MAX_MODULES:
            raise Unknown("module budget exceeded")
        raw = self.root / (name + ".py")
        if raw.is_symlink() or raw.resolve().parent != self.root:
            raise Unknown("source path escapes the selected root or is a symbolic link")
        if not raw.is_file():
            raise Unknown(f"unresolved local module: {name}")
        with raw.open("rb") as stream:
            source = stream.read(MAX_BYTES + 1)
        if len(source) > MAX_BYTES:
            raise Unknown("source byte budget exceeded")
        tree = ast.parse(source.decode("utf-8-sig"))
        if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
            raise Unknown("syntax-tree budget exceeded")
        defs, imports = {}, {}
        for stmt in tree.body:
            if (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            if isinstance(stmt, ast.ImportFrom) and stmt.level == 0 and stmt.module:
                for item in stmt.names:
                    key = item.asname or item.name
                    if not NAME.fullmatch(stmt.module) or not NAME.fullmatch(key):
                        raise Unknown(
                            "only explicit named imports from adjacent modules are supported"
                        )
                    if key in defs or key in imports:
                        raise Unknown(f"module binding shadowed: {key}")
                    imports[key] = (stmt.module, item.name)
            elif isinstance(stmt, ast.FunctionDef):
                if stmt.name in defs or stmt.name in imports:
                    raise Unknown(f"module binding shadowed: {stmt.name}")
                defs[stmt.name] = stmt
            else:
                raise Unknown(f"unsupported module-level {type(stmt).__name__} in {name}")
        self.cache[name] = defs, imports
        return defs, imports

    def check_import_graph(self, module, chain=(), seen=None):
        if seen is None:
            seen = set()
        if module in chain:
            raise Unknown("cyclic import graph")
        if module in seen:
            return
        if len(chain) >= MAX_DEPTH:
            raise Unknown("import depth budget exceeded")
        _, imports = self.load(module)
        for target in sorted({m for m, _ in imports.values()}):
            self.check_import_graph(target, (*chain, module), seen)
        seen.add(module)

    def function(self, module, name, arg, stack=()):
        pair = module, name
        self.calls += 1
        if pair in stack:
            raise Unknown("cyclic call/import summary")
        if self.calls > MAX_CALLS or len(stack) >= MAX_DEPTH:
            raise Unknown("function summary budget exceeded")
        defs, imports = self.load(module)
        if name in imports:
            return self.function(*imports[name], arg, (*stack, pair))
        if name not in defs:
            raise Unknown(f"unresolved function: {module}.{name}")
        fn = defs[name]
        p = fn.args
        if (
            len(p.args) != 1
            or p.posonlyargs
            or p.kwonlyargs
            or p.vararg
            or p.kwarg
            or p.defaults
            or fn.decorator_list
            or fn.returns
            or p.args[0].annotation
            or getattr(fn, "type_params", ())
        ):
            raise Unknown("expected an undecorated, unannotated, one-argument function")
        env = {p.args[0].arg: arg}
        bound_locally = {
            item.id
            for item in ast.walk(fn)
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)
        }

        def expr(node):
            where = f"{module}.py:{node.lineno}"
            if isinstance(node, ast.Name) and node.id in env:
                return env[node.id]
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return Term(None)
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
                return later(expr(node.left), expr(node.right))
            if isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords:
                if isinstance(node.func, ast.Attribute) and node.func.attr == "shift":
                    base = expr(node.func.value)
                    if base.offset is None:
                        raise Unknown("shift on a non-series expression")
                    n = integer(node.args[0])
                    if abs(n) > 100000:
                        raise Unknown("shift exceeds offset budget")
                    return Term(base.offset - n, (*base.trace, f"{where} shift({n})"))
                if isinstance(node.func, ast.Name):
                    key = node.func.id
                    if key in env or key in bound_locally:
                        raise Unknown(f"local binding shadows callable: {key}")
                    other, target = imports.get(key, (module, key))
                    got = self.function(other, target, expr(node.args[0]), (*stack, pair))
                    return Term(got.offset, (*got.trace, f"{where} {key}(...)"))
            raise Unknown(f"unsupported or unresolved expression at {where}")

        for p_index, stmt in enumerate(fn.body):
            if (
                isinstance(stmt, ast.Assign)
                and len(stmt.targets) == 1
                and isinstance(stmt.targets[0], ast.Name)
            ):
                env[stmt.targets[0].id] = expr(stmt.value)
            elif isinstance(stmt, ast.Return) and stmt.value and p_index == len(fn.body) - 1:
                return expr(stmt.value)
            elif (
                p_index == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                continue
            else:
                raise Unknown(f"unsupported control flow or statement: {module}.py:{stmt.lineno}")
        raise Unknown("function has no final return")


def analyze(root, module, name):
    try:
        engine = Summary(root)
        engine.check_import_graph(module)
        result = engine.function(module, name, Term(0))
        classification = (
            "constant"
            if result.offset is None
            else "possible_future_read"
            if result.offset > 0
            else "no_future_reference"
        )
        return {
            "result": classification,
            "max_source_offset": result.offset,
            "witness": list(result.trace),
            "modules_read": sorted(engine.cache),
        }
    except (Unknown, UnicodeError, SyntaxError, OSError, RuntimeError) as exc:
        # OS path messages can contain local account paths. Keep only a reason class for OSError.
        reason = type(exc).__name__ if isinstance(exc, OSError) else str(exc)
        return {"result": "abstain", "reason": reason}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("module", help="adjacent module stem; do not supply a path")
    p.add_argument("function")
    args = p.parse_args(argv)
    result = analyze(args.root, args.module, args.function)
    print(json.dumps(result, indent=2))
    return 2 if result["result"] == "abstain" else 0


if __name__ == "__main__":
    raise SystemExit(main())
