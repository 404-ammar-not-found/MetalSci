"""Completed multichannel FIR and template correlation, with explicit transfer boundaries."""

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
from scipy import signal

import metalsci as ms

if __package__:
    from .._timing import measure
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from _timing import measure


def correlation_backends(samples, templates):
    calls = {}
    try:
        import mlx.core as mx
    except ImportError:
        pass
    else:
        with mx.stream(mx.gpu):
            a, b = mx.array(samples), mx.array(templates)
            mx.eval(a, b)

        def mlx_call():
            with mx.stream(mx.gpu):
                result = mx.sum(a * b, axis=-1)
                mx.eval(result)
                return result

        calls["mlx_gpu_resident"] = mlx_call
    try:
        import jax
        import jax.numpy as jnp
    except ImportError:
        pass
    else:
        cpu = jax.devices("cpu")[0]
        x, y = jax.device_put(samples, cpu), jax.device_put(templates, cpu)
        product = jax.jit(lambda u, v: jnp.sum(u * v, axis=-1))
        calls["jax_cpu_jit"] = lambda: product(x, y).block_until_ready()
    return calls


def run(rows, width, reps):
    rng = np.random.default_rng(42)
    samples, templates = rng.standard_normal(
        (2, rows, width), dtype=np.float32
    )
    taps = signal.firwin(31, 0.2).astype("f")
    x, y, h = map(ms.tensor, (samples, templates, taps))
    results = {}
    for name, fn, host, operands, inputs in [
        (
            "lowpass",
            lambda a, b: a.fir(b),
            lambda a, b: signal.lfilter(b, [np.float32(1)], a),
            (samples, taps),
            (x, h),
        ),
        (
            "correlation",
            lambda a, b: (a * b).sum(-1),
            lambda a, b: np.einsum("ij,ij->i", a, b),
            (samples, templates),
            (x, y),
        ),
    ]:
        expected = host(*(a.astype("d") for a in operands))
        with (
            ms.compile_graph(fn, *inputs) as plan,
            ms.compile_graph(fn, *inputs, fusion="force") as forced,
        ):
            ms.testing.assert_same_bits(plan.execute(), forced.execute())
            calls = {
                "scipy_host" if name == "lowpass" else "numpy_host": lambda: (
                    host(*operands)
                ),
                "resident": plan.execute,
                **(
                    {"resident_forced": forced.execute}
                    if name == "correlation"
                    else {}
                ),
                "host_with_transfers": lambda: plan.execute(
                    *map(ms.tensor, operands)
                ).numpy(),
            }
            if name == "correlation":
                calls.update(correlation_backends(samples, templates))
            errors = {}
            for label, call in calls.items():
                value = call()
                actual = (
                    value.numpy()
                    if isinstance(value, ms.Tensor)
                    else np.asarray(value)
                )
                # A dot product can nearly cancel, so bound absolute error in units of the input norms.
                scale = np.linalg.norm(
                    samples.astype("d"), axis=-1
                ) * np.linalg.norm(operands[1].astype("d"), axis=-1)
                bound = 5e-6 * scale if name == "correlation" else 2e-6
                if not np.all(np.abs(actual - expected) <= bound):
                    raise AssertionError((name, label))
                errors[label] = float(np.max(np.abs(actual - expected)))
            results[name] = dict(
                timing=measure(calls, reps),
                max_abs_error=errors,
                plan=plan.explain(),
            )
    return dict(
        device=ms.device_name(),
        macos=platform.mac_ver()[0],
        shape=[rows, width],
        reps=reps,
        results=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=1024)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--reps", type=int, default=31)
    args = parser.parse_args()
    if min(args.rows, args.width, args.reps) < 1:
        parser.error("expected positive dimensions and sample count")
    print(json.dumps(run(**vars(args)), indent=2))
