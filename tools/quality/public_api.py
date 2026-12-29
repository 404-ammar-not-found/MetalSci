"""Read public Python contracts without loading Metal, NumPy or optional integrations."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from functools import cache
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "python/metalsci"


@dataclass(frozen=True)
class Entry:
    name: str
    kind: str
    signature: str
    doc: str
    source: str
    line: int


@cache
def module(name):
    path = ROOT / "python" / name.replace(".", "/")
    package = path.is_dir()
    path = path / "__init__.py" if package else path.with_suffix(".py")
    tree = ast.parse(path.read_text(), filename=str(path))
    exports, symbols = None, {}
    for n in tree.body:
        if isinstance(n, ast.ImportFrom) and n.level:
            base = resolve_name(
                "." * n.level + (n.module or ""),
                name if package else name.rpartition(".")[0],
            )
            for item in n.names:
                symbols[item.asname or item.name] = (base, item.name)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            symbols[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in (
                n.targets if isinstance(n, ast.Assign) else [n.target]
            ):
                if isinstance(target, ast.Name) and target.id == "__all__":
                    if isinstance(n, ast.AugAssign):
                        exports.extend(ast.literal_eval(n.value))
                    else:
                        exports = list(ast.literal_eval(n.value))
                for key in ast.walk(target):
                    if isinstance(key, ast.Name):
                        symbols[key.id] = n
    if exports is None:
        exports = [
            k
            for k, v in symbols.items()
            if not k.startswith("_") and not isinstance(v, tuple)
        ]
    if len(set(exports)) != len(exports):
        raise ValueError(f"duplicate exports in {name}")
    return path.relative_to(ROOT).as_posix(), tree, exports, symbols


def resolve(mod, key, seen=()):
    if (mod, key) in seen:
        raise ValueError(f"cyclic export: {mod}.{key}")
    path, tree, _, symbols = module(mod)
    node = symbols[key]
    if isinstance(node, tuple):
        parent, original = node
        sub = ROOT / "python" / parent.replace(".", "/") / original
        if sub.with_suffix(".py").exists() or sub.is_dir():
            return module(parent + "." + original)[:2]
        return resolve(parent, original, (*seen, (mod, key)))
    return path, node


def function(n, name, member=False):
    args = ast.unparse(n.args)
    if member:
        for prefix in ("self", "cls"):
            if args == prefix or args.startswith(prefix + ", "):
                args = args[len(prefix) + 2 :]
    returns = " -> " + ast.unparse(n.returns) if n.returns else ""
    return f"{name}({args}){returns}"


def entries(name, path, node):
    def record(n, key, kind, signature, doc=""):
        if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.Module)):
            doc = ast.get_docstring(n) or doc
        return Entry(key, kind, signature, doc, path, getattr(n, "lineno", 1))

    if isinstance(node, ast.Module):
        yield record(node, name, "module", name)
    elif isinstance(node, ast.FunctionDef):
        yield record(node, name, "function", function(node, name))
    elif isinstance(node, ast.ClassDef):
        methods = {
            n.name: n for n in node.body if isinstance(n, ast.FunctionDef)
        }
        fields = [
            n
            for n in node.body
            if isinstance(n, ast.AnnAssign)
            and isinstance(n.target, ast.Name)
            and not n.target.id.startswith("_")
        ]
        if "__init__" in methods:
            signature = function(methods["__init__"], name, True).removesuffix(
                " -> None"
            )
        elif any(
            ast.unparse(d).startswith("dataclass") for d in node.decorator_list
        ):
            params = [
                n
                for n in fields
                if not (
                    isinstance(n.value, ast.Call)
                    and any(
                        kw.arg == "init"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in n.value.keywords
                    )
                )
            ]
            signature = (
                name + "(" + ", ".join(ast.unparse(n) for n in params) + ")"
            )
        else:
            signature = name
        yield record(node, name, "class", signature)
        for key, n in methods.items():
            if key.startswith("_") and key != "__call__":
                continue
            label = name + "." + key
            prop = any(ast.unparse(d) == "property" for d in n.decorator_list)
            yield record(
                n,
                label,
                "property" if prop else "method",
                label if prop else function(n, label, True),
            )
        for n in fields:
            if n.target.id not in methods:
                yield record(
                    n, name + "." + n.target.id, "field", ast.unparse(n)
                )
        if "__init__" in methods:
            seen = {n.target.id for n in fields} | set(methods)
            for n in ast.walk(methods["__init__"]):
                if (
                    isinstance(n, ast.Attribute)
                    and isinstance(n.ctx, ast.Store)
                    and isinstance(n.value, ast.Name)
                ):
                    if (
                        n.value.id == "self"
                        and not n.attr.startswith("_")
                        and n.attr not in seen
                    ):
                        seen.add(n.attr)
                        yield record(
                            n,
                            name + "." + n.attr,
                            "attribute",
                            name + "." + n.attr,
                        )
        for n in node.body:
            if isinstance(n, ast.Assign):
                for target in n.targets:
                    if isinstance(
                        target, ast.Name
                    ) and not target.id.startswith("_"):
                        yield record(
                            n,
                            name + "." + target.id,
                            "attribute",
                            ast.unparse(n),
                        )
    else:
        yield record(node, name, "constant", ast.unparse(node))


def inventory():
    groups = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        parts = path.relative_to(PACKAGE).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if any(part.startswith("_") for part in parts):
            continue
        mod = ".".join(("metalsci", *parts))
        rows = []
        for key in module(mod)[2]:
            rows.extend(entries(mod + "." + key, *resolve(mod, key)))
        groups[mod] = rows
    # Objects returned by public factories, not names to import at package scope.
    for mod, key in [
        ("_dispatch.compiler", "CompiledFunction"),
        ("_core.integer", "IntView"),
        ("_core.specs", "Spec"),
        ("_capi.async_mps", "MetalJob"),
        ("_capi.mlp", "Mlp"),
    ]:
        path, node = resolve("metalsci." + mod, key)
        for row in entries(key, path, node):
            if row.kind != "class":
                groups.setdefault("Returned objects", []).append(row)
    path, factory = resolve("metalsci", "compile_pointwise")
    for n in factory.body:
        if isinstance(n, ast.FunctionDef) and n.name == "call":
            key = "PointwiseFunction.__call__"
            groups["Returned objects"].append(
                Entry(
                    key,
                    "method",
                    function(n, key),
                    "Evaluate the typed expression on resident arguments. Supply a matching disjoint out to reuse storage.",
                    path,
                    n.lineno,
                )
            )
        if isinstance(n, ast.Assign) and isinstance(
            n.targets[0], ast.Attribute
        ):
            target = n.targets[0]
            if ast.unparse(target.value) == "call" and target.attr in (
                "cache_clear",
                "cache_info",
            ):
                key = "PointwiseFunction." + target.attr
                doc = (
                    "Discard cached typed programs and reset statistics."
                    if target.attr == "cache_clear"
                    else "Return cache hits, misses, maximum size and current size by arity and dtype."
                )
                groups["Returned objects"].append(
                    Entry(key, "method", key + "()", doc, path, n.lineno)
                )
    return groups


if __name__ == "__main__":
    for mod, rows in inventory().items():
        print(
            mod,
            len(rows),
            [
                r.name.split(".")[-1]
                for r in rows
                if not r.doc and r.kind in ("function", "method", "class")
            ],
        )
