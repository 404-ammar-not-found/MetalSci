"""Negative controls for the portable checks. Uses only the standard library."""

import unittest
from pathlib import Path

from check_repo import broken_links, violations, native_violations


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
