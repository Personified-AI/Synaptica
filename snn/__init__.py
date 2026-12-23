from __future__ import annotations

from typing import Any

from .dynamics import ConductanceSNN, MicroGrid, SNNConfig, SpikeTrace
from .memfile import MemoryFile, MemoryFileError
from .store import SegmentStore, SegmentStoreError

__all__ = [
    "ConductanceSNN",
    "MemoryFile",
    "MemoryFileError",
    "MicroGrid",
    "RecallResult",
    "SNNConfig",
    "SegmentStore",
    "SegmentStoreError",
    "SpikeTrace",
    "SynapticaMemory",
]


def __getattr__(name: str) -> Any:
    if name in ("RecallResult", "SynapticaMemory"):
        from . import memory

        return getattr(memory, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
