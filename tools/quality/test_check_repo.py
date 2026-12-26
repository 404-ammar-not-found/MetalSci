"""Negative controls for the portable checks. Uses only the standard library."""
import unittest
from pathlib import Path

from check_repo import broken_links, violations, native_violations


class RepositoryChecks(unittest.TestCase):
    def test_forbidden_edges(self):
        for source in ('import metalsci.linalg', 'from .. import linalg',
                       'from metalsci import linalg as la', 'import mlx.core',
                       'def late():\n    from .._dispatch import matmul'):
            with self.subTest(source=source):
                self.assertTrue(list(violations(Path('_capi/example.py'), source)))

    def test_exception_requires_local_import(self):
        path = Path('_core/tensor.py')
        edge = 'from ..linalg import matmul'
        self.assertTrue(list(violations(path, edge)))
        self.assertFalse(list(violations(path, 'def product():\n    ' + edge)))
        self.assertFalse(list(violations(path, 'from .. import _capi')))

    def test_native_boundary(self):
        for name in ('metalsci/capi/metal_capi.h', '../capi/buffer_handle.h', 'Python.h'):
            self.assertTrue(list(native_violations(Path('graph.cpp'), f'#include <{name}>')))

    def test_missing_targets(self):
        source = '[bad](missing.md#anchor) [web](https://example.org) `tools/absent.py`'
        self.assertEqual(len(list(broken_links(Path(__file__), source))), 2)


if __name__ == '__main__':
    unittest.main()
