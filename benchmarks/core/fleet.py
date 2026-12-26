"""Read multiple history JSONL files without importing MetalSci or probing hardware."""
import argparse
import json
import math
from pathlib import Path
from statistics import median


def matching(current, records):
    return [r for r in records if r.get('accepted', True) and r['environment'] == current['environment']]


def regressions(current, records):
    """Flag changes beyond both 15% and three typical within-run MADs."""
    prior = matching(current, records)[-5:]
    changes = {}
    for name, row in current['results'].items():
        samples = [r['results'][name] for r in prior if name in r['results']]
        if not samples:
            continue
        base = median(s['median_us'] for s in samples)
        noise = max(row['mad_us'], median(s['mad_us'] for s in samples),
                    median(abs(s['median_us']-base) for s in samples))
        if base > 0 and row['median_us']-base > max(0.15*base, 3*noise):
            changes[name] = row['median_us']/base-1
    return changes


def histories(paths):
    unique = {}
    for path in paths:
        with path.open() as src:
            for number, line in enumerate(src, 1):
                try:
                    row = json.loads(line)
                    env = row['environment']
                    if not all(env[k] for k in ('device', 'model', 'protocol')):
                        raise ValueError('missing hardware or protocol')
                    if not isinstance(row['time'], str) or not isinstance(row.get('accepted', True), bool):
                        raise ValueError('bad timestamp or acceptance flag')
                    if not isinstance(row['results'], dict) or not row['results']:
                        raise ValueError('missing measurements')
                    for sample in row['results'].values():
                        for key in ('median_us', 'mad_us'):
                            if not math.isfinite(sample[key]) or sample[key] < 0:
                                raise ValueError('invalid measurement')
                    unique[json.dumps(row, sort_keys=True)] = row
                except (KeyError, TypeError, ValueError) as err:
                    raise ValueError(f'{path}:{number}: invalid history: {err}') from err
    return sorted(unique.values(), key=lambda r: r['time'])


def report(records):
    groups = {}
    for record in records:
        key = json.dumps(record['environment'], sort_keys=True)
        groups.setdefault(key, []).append(record)
    for rows in groups.values():
        accepted = matching(rows[-1], rows)
        samples = accepted[-5:]
        names = sorted({k for r in samples for k in r['results']})
        yield dict(environment=rows[-1]['environment'], accepted=len(accepted), rejected=len(rows)-len(accepted),
                   latest=rows[-1]['time'], latest_accepted=rows[-1].get('accepted', True),
                   baseline_us={name: median(r['results'][name]['median_us'] for r in samples
                                             if name in r['results']) for name in names})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args()
    for group in report(histories(args.files)):
        print(json.dumps(group, sort_keys=True))
