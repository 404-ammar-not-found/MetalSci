"""Count syntax sites and file coverage, not runtime frequency or tensor types."""

import ast
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BINARY = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
    ast.MatMult: "@",
}
CALLS = (
    "reshape",
    "ravel",
    "asarray",
    "ascontiguousarray",
    "empty",
    "zeros",
    "ones",
    "eye",
    "sum",
    "abs",
    "maximum",
    "sqrt",
    "exp",
)


def primitives(path):
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            yield BINARY[type(node.op)]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            yield node.func.attr


def main():
    for folder in ("python/metalsci", "examples", "benchmarks"):
        sites, files = Counter(), Counter()
        for path in (ROOT / folder).rglob("*.py"):
            counts = Counter(primitives(path))
            sites.update(counts)
            files.update(counts.keys())
        print(f"{folder:20} sites  files")
        for name in (*BINARY.values(), *CALLS):
            print(f"{name:20} {sites[name]:5}  {files[name]:5}")


if __name__ == "__main__":
    main()
