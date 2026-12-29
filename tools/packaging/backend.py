"""PEP 517 backend: bundle the C ABI for normal wheels, keep editable builds local."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from setuptools import build_meta

import build_wheel as release

build_sdist = build_meta.build_sdist
build_editable = build_meta.build_editable
prepare_metadata_for_build_editable = (
    build_meta.prepare_metadata_for_build_editable
)
prepare_metadata_for_build_wheel = build_meta.prepare_metadata_for_build_wheel


def build_wheel(
    wheel_directory, config_settings=None, metadata_directory=None
):
    # The release matrix builds its own variant (optional FFI / nanobind),
    # then explicitly requests just the Python payload from this backend.
    if (config_settings or {}).get("metalsci-payload") == "1":
        return build_meta.build_wheel(
            wheel_directory, None, metadata_directory
        )
    out = Path(wheel_directory).resolve()
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        lib = release.build_native(
            release.REPO, work / "native", "14.0", None, ""
        )
        tag = "py3-none-" + release.platform_tag(
            release.inspect_dylib(lib, False)
        )
        pure = work / build_meta.build_wheel(
            str(work), config_settings, metadata_directory
        )
        release.WHEEL_TOOL = [sys.executable, "-m", "wheel"]
        wheel = release.retag(pure, lib, tag, work / "unpack", out)
        release.verify_wheel(wheel, tag, lib)
        return wheel.name
