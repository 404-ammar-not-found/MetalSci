"""Benchmark forced host fit arms and atomically write a checked local profile."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.scientific.fit_curves import demo, predict
from metalsci.optimize import curve_fit
from metalsci.optimize.calibration import _SCHEMA, _environment, _routes, _summary, _winner


def _check(model, x, y, results):
    for arm, r in results.items():
        if r.backend != arm:
            raise RuntimeError(f'expected {arm}, got {r.backend}')
        if (not r.converged.all() or not np.isfinite(r.params).all()
                or not np.isfinite(r.rss).all() or np.any(r.rss < 0)):
            raise RuntimeError(f'{arm}: invalid or unconverged fit')
        # Independent float64 residual on the noisy synthetic workload.
        chunk = max(1, 1_000_000 // len(x))
        for i in range(0, len(y), chunk):
            rows = slice(i, i + chunk)
            residual = predict(model, x.astype(float), r.params[rows].astype(float)) - y[rows]
            rss = np.sum(residual**2, axis=-1)
            if not np.allclose(r.rss[rows], rss, rtol=1e-4, atol=1e-10):
                raise RuntimeError(f'{arm}: inconsistent residual')
            # demo() adds sigma=.01 noise; reject even shared gross misfits.
            if np.any(rss > len(x) * .05**2):
                raise RuntimeError(f'{arm}: residual exceeds synthetic noise budget')
    cpu, metal = results['cpu'], results['metal']
    if (not np.allclose(cpu.params, metal.params, atol=6e-5, rtol=4e-5)
            or not np.allclose(cpu.rss, metal.rss, rtol=1e-4, atol=0)):
        raise RuntimeError('CPU and Metal fit quality disagree')


def measure(model, batch, samples, args):
    x, y, start = demo(model, batch, samples, args.seed)
    times = {'cpu': [], 'metal': []}
    for i in range(args.reps + 1):
        results = {}
        for arm in (reversed(times) if i % 2 else times):
            t = time.perf_counter_ns()
            results[arm] = curve_fit(model, x, y, None if args.estimate else start,
                                     max_iter=args.max_iter, backend=arm)
            elapsed = time.perf_counter_ns() - t
            if i:  # discard one warmup per arm
                times[arm].append(elapsed / 1e6)
        _check(model, x, y, results)
    c, dc = _summary(times['cpu'])
    g, dg = _summary(times['metal'])
    winner = _winner(times['cpu'], times['metal']) or 'static'
    print(f'{model},{batch},{samples},{c:.4f},{dc:.4f},{g:.4f},{dg:.4f},{winner}')
    return dict(model=model, batch=batch, samples=samples, max_iter=args.max_iter,
                automatic=args.estimate, quality_passed=True,
                cpu_ms=times['cpu'], metal_ms=times['metal'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=('gaussian', 'exponential'),
                        default=['gaussian', 'exponential'])
    parser.add_argument('--batches', nargs='+', type=int, default=[1, 128, 1024])
    parser.add_argument('--samples', nargs='+', type=int, default=[64, 512, 1024])
    parser.add_argument('--reps', type=int, default=9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max-iter', type=int, default=40)
    parser.add_argument('--estimate', action='store_true')
    args = parser.parse_args()
    if not 5 <= args.reps <= 101 or not 1 <= args.max_iter <= 256:
        parser.error('need 5..101 repeats and 1..256 iterations')
    if (min(args.batches) < 1 or min(args.samples) < 4 or args.seed < 0
            or max(args.batches) * max(32, max(args.samples)) > 2**31 - 1):
        parser.error('invalid grid or seed')
    print('model,batch,samples,cpu_ms,cpu_mad,metal_ms,metal_mad,choice')
    records = [measure(model, b, n, args) for model in dict.fromkeys(args.models)
               for b in dict.fromkeys(args.batches) for n in dict.fromkeys(args.samples)]
    profile = dict(schema=_SCHEMA, created=time.time(), environment=_environment(),
                   seed=args.seed, records=records)
    _routes(profile)  # never replace a working file with an unusable one
    f = NamedTemporaryFile(dir=args.output.parent, mode='w', delete=False)
    tmp = Path(f.name)
    try:
        with f:
            json.dump(profile, f, indent=2, allow_nan=False)
        tmp.replace(args.output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
