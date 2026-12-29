"""Negative controls for the portable checks. Uses only the standard library."""

import unittest
from pathlib import Path

from check_repo import (
    broken_links,
    cast_violations,
    entry_violations,
    native_violations,
    violations,
)


class RepositoryChecks(unittest.TestCase):
    def test_export_tuples(self):
        path = Path("ml.py")
        self.assertEqual(list(violations(path, '__all__ = ("fit",)')), [])
        for source in (
            '__all__ = ["fit"]',
            '__all__ = ("fit")',
            '__all__ += ["fit"]',
        ):
            self.assertIn(
                "declare __all__ as a tuple", next(violations(path, source))
            )

    def test_c_entry_clears_last_error(self):
        path = Path("a.mm")
        good = (
            "int metal_x(int n) {\n  metalsci::capi::clear_last_error();\n",
            "void metal_x_free(void *h) {\n  delete h;\n",
            "const char *metal_last_error(void) {\n  return m;\n",
            "int metal_size(void *p) { return 0; }\n",
        )
        for source in good:
            self.assertEqual(list(entry_violations(path, source)), [], source)
        for source in (
            "int metal_x(int n) {\n  if (n < 1)\n",
            "void *metal_make(int n,\n                 int m) {\n  try {\n",
        ):
            self.assertIn(
                "clear_last_error", next(entry_violations(path, source))
            )
        for source in (
            "void metal_x_free(void *h) {\n  metalsci::capi::clear_last_error();\n}\n",
            'void metal_x_close(void *h) {\n  try {\n    g(h);\n  } catch (...) {\n    record("x");\n  }\n}\n',
        ):
            self.assertIn(
                "must not change", next(entry_violations(path, source))
            )
        # The body ends at its closing brace; a later function may clear.
        later = (
            "void metal_x_free(void *h) {\n  delete h;\n}\n"
            "int metal_y(void) {\n  metalsci::capi::clear_last_error();\n"
        )
        self.assertEqual(list(entry_violations(path, later)), [])

    def test_named_casts(self):
        path = Path("a.mm")
        for source in (
            "auto n = static_cast<size_t>(m);",
            "(void)unused;",
            "f(size_t);",
            "x = sizeof(int) + sizeof(uint32_t);",
            "^(size_t c) { return c; }",
            "// (int)x in a comment",
            'printf("(int)%d", 1);',
        ):
            self.assertEqual(list(cast_violations(path, source)), [], source)
        for source in (
            "auto n = (size_t)m;",
            "return (double)(a + b);",
            "y = f((long long)n, (int)-1);",
            "offset:(NSUInteger)(i * b)",
            "auto x = (int)(size_t)v;",
        ):
            self.assertIn("named cast", next(cast_violations(path, source)))

    def test_finalizers_replace_del(self):
        source = "class Owner:\n    def __del__(self):\n        pass"
        self.assertEqual(
            list(violations(Path("ml.py"), source)),
            [
                "ml.py:2: release native handles with weakref.finalize, "
                "not __del__"
            ],
        )

    def test_frozen_module_data(self):
        path = Path("ml.py")
        for source in (
            "_NAMES = ('a',)",
            "_KINDS = frozenset({'a'})",
            "_CODES = MappingProxyType({'a': 0})",
            "def f():\n    cache = {}\n    return cache",
        ):
            self.assertEqual(list(violations(path, source)), [], source)
        for source in (
            "_NAMES = ['a']",
            "_CODES = {'a': 0}",
            "_KINDS: set[str] = {'a'}",
            "_SQUARES = [k * k for k in range(3)]",
        ):
            self.assertIn("MappingProxyType", next(violations(path, source)))

    def test_operator_columns(self):
        import csv
        import tempfile

        from operator_schema import SCHEMA, contracts

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ops.csv"
            with SCHEMA.open() as stream, path.open("w", newline="") as out:
                csv.writer(out).writerows(
                    row[::-1] for row in csv.reader(stream)
                )
            self.assertEqual(list(contracts(path)), list(contracts()))
            original = path.read_text()
            for bad in (
                original.replace("host,", "entry,", 1),
                original.replace("mps metal cpu", "mps auto cpu"),
                original.replace("mps metal cpu", "mps metal mps"),
            ):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    list(contracts(path))

    def test_portable_contracts(self):
        import tempfile
        from unittest.mock import patch

        import api_reference

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "API.md"
            with patch.object(api_reference, "OUTPUT", output):
                expected = list(api_reference.operations(False))
                row = next(
                    line for line in expected if "linalg.matmul" in line
                )
                self.assertIn("| mps, metal | mps, metal, cpu |", row)
                for old in ("| mps, metal |", "| mps, metal, cpu |"):
                    output.write_text(
                        "\n".join(expected).replace(old, "| mps, fictional |")
                    )
                    self.assertEqual(
                        list(api_reference.operations(False)), expected
                    )

    def test_forbidden_edges(self):
        for source in (
            "import metalsci.linalg",
            "from .. import linalg",
            "from metalsci import linalg as la",
            "import mlx.core",
            "def late():\n    from .._dispatch import matmul",
        ):
            with self.subTest(source=source):
                self.assertTrue(
                    list(violations(Path("_capi/example.py"), source))
                )

    def test_bootstrap_policy(self):
        adapter = Path("_integrations/mlx_bootstrap.py")
        self.assertFalse(
            list(
                violations(
                    adapter, "from .._bootstrap import _required_successes"
                )
            )
        )
        self.assertTrue(
            list(violations(adapter, "from ..stats import bootstrap"))
        )
        for source in ("from . import stats", "import mlx.core"):
            self.assertTrue(list(violations(Path("_bootstrap.py"), source)))

    def test_exception_requires_local_import(self):
        path = Path("_core/tensor.py")
        edge = "from ..linalg import matmul"
        self.assertTrue(list(violations(path, edge)))
        self.assertFalse(list(violations(path, "def product():\n    " + edge)))
        self.assertFalse(list(violations(path, "from .. import _capi")))

    def test_native_boundary(self):
        for name in (
            "metalsci/capi/metal_capi.h",
            "../capi/buffer_handle.h",
            "Python.h",
        ):
            self.assertTrue(
                list(
                    native_violations(Path("graph.cpp"), f"#include <{name}>")
                )
            )

    def test_missing_targets(self):
        source = "[bad](missing.md#anchor) [web](https://example.org) `tools/absent.py`"
        self.assertEqual(len(list(broken_links(Path(__file__), source))), 2)


if __name__ == "__main__":
    unittest.main()
