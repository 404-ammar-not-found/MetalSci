"""Compare matched CPU epoch builds; train PGO on a different sample count."""

import itertools
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        compiler = [
            "clang++",
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-ffp-contract=off",
            "-Iinclude",
            "src/ops/cluster/emeans.cpp",
            "benchmarks/core/epoch.cpp",
        ]
        raw = work / "train.profraw"
        prof = work / "train.profdata"
        subprocess.run(
            compiler
            + [f"-fprofile-instr-generate={raw}", "-o", work / "train"],
            check=True,
            cwd=ROOT,
        )
        subprocess.run(
            [work / "train", "3072"], check=True, stdout=subprocess.DEVNULL
        )
        subprocess.run(
            ["xcrun", "llvm-profdata", "merge", raw, "-o", prof], check=True
        )
        modes = {
            "base": ["-Rpass=loop-vectorize", "-Rpass-missed=loop-vectorize"],
            "thin": ["-flto=thin"],
            "pgo": [f"-fprofile-instr-use={prof}"],
        }
        for mode, flags in modes.items():
            subprocess.run(
                compiler + flags + ["-o", work / mode], check=True, cwd=ROOT
            )
        results = {k: [] for k in modes}
        reference = None
        for order in list(itertools.permutations(modes)) * 2:
            for mode in order:
                value, bits = subprocess.check_output(
                    [work / mode, "4096"], text=True
                ).split()
                if reference is None:
                    reference = bits
                assert reference == bits
                results[mode].append(float(value))
        for mode, samples in results.items():
            median = statistics.median(samples)
            print(
                mode,
                median,
                statistics.median(abs(median - x) for x in samples),
                "us/epoch",
            )


if __name__ == "__main__":
    main()
