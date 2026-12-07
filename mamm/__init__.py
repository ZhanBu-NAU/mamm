# -*- coding: utf-8 -*-
"""MAMM: Minimum-Adjustment and Maximum-Modularity consensus reaching.

Reference implementation of the MAMM-enabled consensus-reaching process (CRP)
over sparse preferences, of the unified weighted assessment, and of the
community-aware baselines used for comparison.
"""
from .data import DATASETS, DATASET_ROOT, SparseInstance, build_instance, load_dataset
from .engine import Engine
from .metrics import assess

__version__ = "1.0.0"

__all__ = [
    "DATASETS",
    "DATASET_ROOT",
    "Engine",
    "SparseInstance",
    "assess",
    "build_instance",
    "load_dataset",
]
