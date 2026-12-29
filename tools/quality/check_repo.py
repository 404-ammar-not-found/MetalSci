"""Portable source checks. Never import MetalSci or require a Metal device."""

from __future__ import annotations

import ast
import re
from importlib.util import resolve_name
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "python/metalsci"

# Direct edges only. Adding a new internal package requires an explicit policy.
ALLOWED = {
    "errors": set(),
    "sparse": {"_validation", "_capi", "_core", "dtypes", "errors"},
    "cluster": {"_validation", "_capi", "_core", "errors", "spatial"},
    "_sampling": {"_core", "_validation", "spatial", "random"},
    "control": {"_validation", "_capi", "_core", "random", "errors"},
    "spatial": {"_capi", "_core", "errors"},
    "neighbors": {"_capi", "_core", "_validation", "errors", "spatial"},
    "dtypes": set(),
    "_validation": {"errors", "dtypes"},
    "_bootstrap": set(),
    "routing": {"_validation"},
    "_capi": {"errors", "routing", "_validation"},
    "_core": {"dtypes", "errors", "_validation", "_capi"},
    "_dispatch": {"dtypes", "errors", "_validation", "_capi", "_core"},
    "_integrations": {"_validation", "_bootstrap", "optimize"},
    "operators": {"dtypes", "linalg", "routing", "_core", "_dispatch"},
}
# Narrow local imports through public facades, never at module initialisation.
LAZY = {
    "_core.views": {"linalg.matmul"},
    "_core.tensor": {"linalg.matmul", "repro.sum_resident"},
    "_integrations.mlx_grad": {"mlx.curve_fit"},
    "_integrations.mlx_bootstrap": {"mlx.curve_fit"},
}


def violations(path: Path, source: str):
    """Yield export and dependency errors for a path relative to the package root."""
    parts = path.with_suffix("").parts
    layer = parts[0]
    if layer.startswith("_") and len(parts) > 1 and layer not in ALLOWED:
        yield f"{path}: no dependency policy for {layer}"
    tree = ast.parse(source, filename=str(path))
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            continue
        targets = (
            node.targets if isinstance(node, ast.Assign) else (node.target,)
        )
        if isinstance(node.value, ast.Tuple):
            continue
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            yield f"{path}:{node.lineno}: declare __all__ as a tuple"
    if layer not in ALLOWED:
        return
    module = ".".join(parts)
    package = ".".join(("metalsci", *parts[:-1]))
    local = {
        node
        for fn in ast.walk(tree)
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(fn)
        if isinstance(node, ast.ImportFrom)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = resolve_name(
                "." * node.level + (node.module or ""), package
            )
            names = [f"{base}.{alias.name}" for alias in node.names]
        elif isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        else:
            continue
        for name in names:
            root = name.split(".")[0]
            if root == "metalsci":
                target = name.removeprefix("metalsci.")
                dep = target.split(".")[0]
                if dep == layer or dep in ALLOWED[layer]:
                    continue
                if node in local and target in LAZY.get(module, set()):
                    continue
            elif (
                root not in {"jax", "jaxlib", "mlx", "scipy"}
                or layer == "_integrations"
            ):
                continue
            yield f"{path}:{node.lineno}: {layer} cannot import {name}"


def broken_links(path: Path, source: str):
    for number, line in enumerate(source.splitlines(), 1):
        for href in re.findall(r"\]\(([^\s)#]+)", line):
            if ":" not in href and not (path.parent / href).exists():
                yield f"{path}:{number}: missing Markdown target {href}"
        for ref in re.findall(
            r"(?<![\w/])(?:benchmarks|examples|tests/python|tools)/[\w./-]+\.(?:py|sh|swift)\b",
            line,
        ):
            if not (ROOT / ref).is_file():
                yield f"{path}:{number}: missing script {ref}"


def native_violations(path: Path, source: str):
    """The standalone library must not import the C ABI or Python adapters."""
    for name in re.findall(
        r'^\s*#\s*(?:include|import)\s*[<"]([^>"]+)', source, re.M
    ):
        if {"capi", "bindings", "nanobind", "Python.h"} & set(
            Path(name).parts
        ):
            yield f"{path}: standalone library cannot include {name}"


def main() -> None:
    errors = []
    for tree in ("src", "include/metalsci"):
        for layer in ("core", "graph", "ops", "runtime", "metal", "cpu"):
            for path in (ROOT / tree / layer).rglob("*"):
                if path.suffix in {".h", ".hpp", ".mm", ".cpp"}:
                    errors.extend(native_violations(path, path.read_text()))
    for path in sorted(PACKAGE.rglob("*.py")):
        errors.extend(violations(path.relative_to(PACKAGE), path.read_text()))
    # Local plans and assistant notes are not distributed documentation.
    pages = [
        ROOT / name
        for name in (
            "README.md",
            "CONTRIBUTING.md",
            "kernels/README.md",
            "site-src/README.md",
        )
    ]
    pages.extend((ROOT / "docs").rglob("*.md"))
    for path in sorted(pages):
        errors.extend(broken_links(path, path.read_text()))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Dependency rules and {len(pages)} Markdown files checked.")


if __name__ == "__main__":
    main()
