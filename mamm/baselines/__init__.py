# -*- coding: utf-8 -*-
"""Baselines and community detectors.

* :mod:`mamm.baselines.community_aware`: the six community-aware baselines
  (OC-CRP, OC-DC, OC-BC, DCBF, GK-means, SH-BC) under the unified protocol.
* :mod:`mamm.baselines.detectors`: Leiden, LFM and CPM on the trust topology,
  whose output can seed the memberships of the engine.
* :mod:`mamm.baselines.external`: the vendored mechanism library behind four
  of the baselines (used through ``community_aware`` only).
"""
from . import community_aware, detectors

__all__ = ["community_aware", "detectors"]
