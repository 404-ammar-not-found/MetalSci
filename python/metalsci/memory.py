"""MetalSci-owned buffer storage, not driver or whole-device memory."""

from ._capi.buffers import clear_workspace, memory_stats

__all__ = ("stats", "reset_peak_stats", "empty_cache")


def stats() -> dict[str, int]:
    """Owned buffer bytes include idle caches; workspace counters are a subset."""
    return dict(
        zip(
            (
                "allocated_bytes",
                "peak_allocated_bytes",
                "buffers",
                "workspace_cached_bytes",
                "workspace_hits",
            ),
            memory_stats(),
            strict=True,
        )
    )


def reset_peak_stats() -> None:
    """Reset the high water mark to currently owned storage."""
    memory_stats(True)


def empty_cache() -> None:
    """Release idle shared scientific workspace only. Never invalidate a live lease."""
    clear_workspace()
