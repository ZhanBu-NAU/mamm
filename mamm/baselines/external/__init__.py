"""Vendored mechanism library behind four of the community-aware baselines.

This subpackage is a frozen snapshot of the authors' reimplementation library
of SNGDM feedback mechanisms; the paper exercises only the mechanisms OC-CRP,
OC-DC, OC-BC and DCBF, always through mamm.baselines.community_aware (never
directly).  Relative to the library the snapshot was taken from, the edits are
the bounded edge-chunk rules in
community_methods._cr_oca_support_local_labels and
feedback_baselines._edge_distances: per dataset min(N, 2 GB / (8 L)) edges per
chunk instead of fixed 65 536-edge blocks, with per-edge arithmetic and
reduction order unchanged. Two parts that no baseline needs are not carried
along: the library's own earlier mechanism and the topology module that only
it imported. The remaining modules (mechanisms of other papers, the library's
own data loaders and runner) are carried along unmodified so that the four
used mechanisms keep their exact code paths.
"""



from .baseline_registry import (
    BASELINE_DEFAULTS,
    BASELINE_NAMES,
    baseline_defaults,
    create_baseline,
)
from .data import (
    COMPLETION_POLICIES,
    DATASET_NAMES,
    available_profiles,
    complete_preferences,
    load_instance,
    randomize_observation_mask,
)
from .runner import CRPRunner, RoundRecord, RunResult

__all__ = [
    "BASELINE_DEFAULTS",
    "BASELINE_NAMES",
    "COMPLETION_POLICIES",
    "CRPRunner",
    "DATASET_NAMES",
    "RoundRecord",
    "RunResult",
    "available_profiles",
    "baseline_defaults",
    "complete_preferences",
    "create_baseline",
    "load_instance",
    "randomize_observation_mask",
]
