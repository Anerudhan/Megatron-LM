# Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .hybrid_layer_allocation import HybridLayerEntry, MTPSplit, PipelineSplit

__all__ = ["HybridLayerEntry", "MTPSplit", "PipelineSplit"]


def __getattr__(name: str):
    # Core layers import the hybrid interface before the allocation module can load.
    if name in __all__:
        from . import hybrid_layer_allocation

        return getattr(hybrid_layer_allocation, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
