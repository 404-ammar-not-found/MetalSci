"""Read and publish verified example captures without importing MetalSci."""

import ast
from datetime import date
import hashlib
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parent / "examples"


def examples(directory):
    entries = json.loads((directory / "examples.json").read_text())
    ids = {ex["id"] for ex in entries}
    if len(ids) != len(entries) or ids != {
        p.stem for p in directory.glob("*.py")
    }:
        raise ValueError(
            "Downloadable scripts must have unique example entries"
        )
    return entries


def _digest(script, code, output, exit_code):
    ast.parse(code, filename=str(script))
    if exit_code != 0 or not output.strip():
        raise ValueError(
            f"Invalid or stale capture: {script.stem}; rerun capture.py"
        )
    return hashlib.sha256((code + "\0" + output).encode()).hexdigest()


def _paths(script):
    base = script.parent / "outputs"
    return base / f"{script.stem}.txt", base / f"{script.stem}.json"


def publish(script, result, env):
    digest = _digest(
        script, script.read_text(), result.stdout, result.returncode
    )
    record = dict(
        env, sha256=digest, captured=date.today().isoformat(), exit_code=0
    )
    metadata = json.dumps(record, indent=2) + "\n"
    output, meta = _paths(script)
    output.parent.mkdir(exist_ok=True)
    output.write_text(result.stdout)
    meta.write_text(metadata)


def load_examples(directory=EXAMPLES):
    entries = examples(directory)
    for ex in entries:
        script = directory / f"{ex['id']}.py"
        output, meta = _paths(script)
        if not output.exists() or not meta.exists():
            raise SystemExit(
                f"error: no captured output for {ex['id']}; run capture.py on a Mac"
            )
        ex["code"] = script.read_text()
        ex["output"] = output.read_text()
        ex["env"] = json.loads(meta.read_text())
        digest = _digest(
            script, ex["code"], ex["output"], ex["env"].get("exit_code")
        )
        if ex["env"].get("sha256") != digest:
            raise ValueError(
                f"Invalid or stale capture: {ex['id']}; rerun capture.py"
            )
        ex["path"] = f"examples/{ex['id']}.html"
    return entries
