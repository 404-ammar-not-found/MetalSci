"""Relative links between output files, independent of the deployment prefix."""

import os
from urllib.parse import urlsplit


def rel(from_path: str, to_path: str) -> str:
    """Relative URL from one output file to another (both relative to site root)."""
    base = os.path.dirname(from_path) or "."
    r = os.path.relpath(to_path, base)
    return r.replace(os.sep, "/")


def local_target(page, href):
    """Resolve a decoded local URL to its output file and fragment, or skip external URLs."""
    url = urlsplit(href)
    if url.scheme or url.netloc or href.startswith("//"):
        return None
    target = (page.parent / url.path).resolve() if url.path else page.resolve()
    if url.path.endswith("/"):
        target /= "index.html"
    return target, url.fragment
