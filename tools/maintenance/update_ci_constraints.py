"""Re-resolve the CI constraints in .github/ci-constraints-requirements.txt.

Needs uv (https://docs.astral.sh/uv/). Run from anywhere; review the diff and
let CI test the new versions before merging.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / ".github/ci-constraints-requirements.txt"
# Everything the workflows install without its own exact pin.
PACKAGES = (
    "numpy",
    "pytest",
    "hypothesis",
    "scikit-learn>=1.6",
    "jax[cpu]>=0.5",
    'scipy-stubs; python_version >= "3.11"',
    "ninja",
    "build",
    "twine",
)


def main() -> None:
    header = "".join(
        line
        for line in TARGET.read_text().splitlines(keepends=True)
        if line.startswith("#")
    )
    with tempfile.TemporaryDirectory() as tmp:
        spec = Path(tmp) / "ci.in"
        spec.write_text("\n".join(PACKAGES) + "\n")
        pins = subprocess.run(
            [
                "uv",
                "pip",
                "compile",
                str(spec),
                "--universal",
                "--python-version",
                "3.10",
                "--upgrade",
                "--no-header",
                "--no-annotate",
            ],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    TARGET.write_text(header + pins)
    print(f"updated {TARGET.relative_to(ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()
