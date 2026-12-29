import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import numpy as np
import pytest

import metalsci as ms


def test_generated_operator_fields():
    import csv
    from pathlib import Path

    with (
        Path(__file__).resolve().parents[3] / "schema/operators.csv"
    ).open() as stream:
        rows = list(csv.DictReader(stream))
    assert tuple(row["name"] for row in rows) == ms.operators.registered()
    for row in rows:
        spec = ms.operators.lookup(row["name"]).spec
        for field in ("opcode", "arity", "flags"):
            assert getattr(spec, field) == int(row[field])
        for field in ("kind", "backend", "entry", "alias", "numerics"):
            assert getattr(spec, field) == row[field]
        assert spec.shape_rule == row["shape"]
        for field in ("storage", "compute", "accumulation"):
            assert getattr(spec.precision, field) == row[field]


def test_contract_inventory():
    for name in ms.operators.registered():
        op = ms.operators.lookup(name)
        assert op.spec.name == name
        assert op.spec.backend in op.resident
        assert op.spec.arity in (1, 2)
        assert (op.spec.entry == "graph") == (op.graph_spec is not None)


def test_composite_outputs():
    data = np.arange(16, dtype="f").reshape(4, 4)
    x = ms.tensor(data)
    out = ms.empty((4, 1))
    assert ms.variance(x, -1, keepdims=True, out=out) is out
    np.testing.assert_allclose(out.numpy(), data.var(1, keepdims=True))
    assert ms.trapezoid(x, keepdims=True, out=out) is out
    np.testing.assert_allclose(
        out.numpy().ravel(), (data[:, 0] + data[:, -1]) * 1.5
    )
    cov = ms.empty((4, 4))
    assert ms.covariance(x, out=cov) is cov
    np.testing.assert_allclose(cov.numpy(), np.cov(data.T), rtol=1e-6)
    grid = ms.tensor([0, 1, 2, 3])
    assert ms.interp_grid(x, grid, grid, out=cov) is cov
    np.testing.assert_array_equal(cov.numpy(), np.minimum(data, 3))
    with pytest.raises(ms.errors.ShapeError):
        ms.covariance(x, out=x)
    with pytest.raises(ms.errors.ShapeError):
        ms.interp_grid(x, grid, grid, out=x)


@pytest.mark.slow
def test_concurrent_graphs_pool_pressure_and_cleanup():
    barrier = Barrier(4, timeout=30)

    def worker(i):
        pool = ms.MemoryPool(65536)
        with pool, ms.full((64, 64), i) as x:
            view = x[::-1, ::2]
            with ms.compile_graph(
                lambda a: ((a + 1) * (a + 1)).sum(1), x
            ) as graph:
                barrier.wait()
                for j in range(100):
                    with ms.full((64, 64), j) as scratch:
                        assert graph.execute().sum() == 4096 * (i + 1) ** 2
                        if j % 10 == 0:
                            assert (scratch + x).sum() == 4096 * (j + i)
                    assert pool.cached_bytes <= 65536
            assert pool.hits >= 90
        assert pool.cached_bytes == 0
        np.testing.assert_array_equal(view.numpy(), np.full((64, 32), i))
        view.close()
        with pytest.raises(ms.errors.ClosedTensorError):
            graph.execute()

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(worker, range(4)))
    gc.collect()
