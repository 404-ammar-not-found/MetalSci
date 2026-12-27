"""Run every example and record its real output for the documentation site.

The site never fakes execution: each "Expected output" panel is the verbatim
stdout of the downloadable script, captured by this tool on a real Apple GPU,
together with the machine and package versions it ran on.

    .venv/bin/python site-src/capture.py            # all examples
    .venv/bin/python site-src/capture.py fit_gaussians

Run it from a MetalSci source checkout with the native library built. A script
that exits nonzero is reported and its previous capture is left untouched.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"
OUT = EXAMPLES / "outputs"


def _versions() -> dict:
    code = (
        "import json, numpy, metalsci\n"
        "v = {'metalsci': metalsci.__version__, 'numpy': numpy.__version__,\n"
        "     'device': metalsci.device_name()}\n"
        "try:\n    import jax; v['jax'] = jax.__version__\n"
        "except Exception:\n    pass\n"
        "print(json.dumps(v))"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True,
                         capture_output=True, text=True).stdout
    v = json.loads(out)
    v["python"] = platform.python_version()
    v["macos"] = platform.mac_ver()[0]
    return v


def main(names: list[str]) -> int:
    meta = json.loads((EXAMPLES / "examples.json").read_text())
    OUT.mkdir(exist_ok=True)
    env = _versions()
    failed = 0
    for ex in meta:
        if names and ex["id"] not in names:
            continue
        script = EXAMPLES / f"{ex['id']}.py"
        print(f"running {script.name} ...", flush=True)
        r = subprocess.run([sys.executable, str(script)], capture_output=True,
                           text=True, cwd=EXAMPLES, timeout=900)
        if r.returncode != 0:
            failed += 1
            print(r.stdout + r.stderr, file=sys.stderr)
            print(f"  FAILED (exit {r.returncode}); keeping previous capture",
                  file=sys.stderr)
            continue
        (OUT / f"{ex['id']}.txt").write_text(r.stdout)
        digest = hashlib.sha256((script.read_text() + '\0' + r.stdout).encode()).hexdigest()
        record = dict(env, sha256=digest, captured=_dt.date.today().isoformat(), exit_code=0)
        (OUT / f"{ex['id']}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(r.stdout)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
