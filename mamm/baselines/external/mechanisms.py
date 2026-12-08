"""Common mechanism contract behind the feedback mechanisms."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

from .backend import EdgeInfluence, NumpyBackend
from .instance import CRPInstance
from .weights import community_edge_influence, uniform_edge_influence


@dataclass(frozen=True)
class FeedbackDiagnostics:
    accepted_responses: int = 0
    direct_feedback_updates: int = 0
    sweeps: int = 0
    membership_change: float = 0.0
    membership_adjustment: float = 0.0
    potential_before: float | None = None
    potential_after: float | None = None
    active_edges: int | None = None
    terminated: bool = True


class InfluenceMechanism(ABC):
    """Stateful response rule consumed by the common CRP runner."""

    name = "mechanism"
    stability_termination_supported = False

    def initialize(self, instance: CRPInstance, backend=None) -> None:
        self.instance = instance
        self.backend = backend or NumpyBackend()
        adjacency = instance.adjacency
        adjacency_csc = instance.adjacency_csc
        self._out_indptr = adjacency.indptr
        self._out_indices = adjacency.indices
        self._in_indptr = adjacency_csc.indptr
        self._in_indices = adjacency_csc.indices
        self._in_degree = np.diff(self._in_indptr)
        self._observation_mask_np = np.asarray(instance.observation_mask, dtype=float)
        self._observation_mask = self._observation_mask_np
        self._evolution_mask_np = np.ones_like(self._observation_mask_np)
        self._evolution_mask = self._evolution_mask_np
        self._beta_np = np.asarray(instance.evolution_beta, dtype=float)
        self._beta = self._beta_np
        self._initial_weights = uniform_edge_influence(
            adjacency, self.backend, observation_mask=self._evolution_mask
        )
        self._weights = self._initial_weights.clone()
        self._initial_memberships = None
        self._rows = self._initial_weights.rows
        self._cols = self._initial_weights.cols
        self._row_ptr = self._initial_weights.row_ptr
        self._out_degree_np = np.diff(self._out_indptr).astype(float)
        self._inverse_out_degree_np = 1.0 / self._out_degree_np
        self._out_degree = self._out_degree_np
        self._edge_rows_np = self._rows
        self._edge_cols_np = self._cols
        csc_rows = np.asarray(self._in_indices, dtype=np.int64)
        csc_cols = np.repeat(
            np.arange(instance.n, dtype=np.int64), self._in_degree.astype(np.int64)
        )
        csr_keys = self._edge_rows_np * instance.n + self._edge_cols_np
        csc_keys = csc_rows * instance.n + csc_cols
        incoming_positions = np.searchsorted(csr_keys, csc_keys)
        if not np.array_equal(csr_keys[incoming_positions], csc_keys):
            raise ValueError("CSR and CSC edge layouts are inconsistent")
        self._in_edge_positions = incoming_positions.astype(np.int64, copy=False)
        self.initialization_metadata = {
            "initial_weight_source": "uniform_fixed_support",
            "consensus_assessment_precedes_first_transition": True,
        }

    def _out_neighbors_of(self, i: int) -> np.ndarray:
        return self._out_indices[self._out_indptr[i] : self._out_indptr[i + 1]]

    def _in_neighbors_of(self, i: int) -> np.ndarray:
        return self._in_indices[self._in_indptr[i] : self._in_indptr[i + 1]]

    def _edge_mean_abs_difference(self, preferences: np.ndarray) -> np.ndarray:
        values = np.asarray(preferences, dtype=float)
        shared = self._evolution_mask_np[self._rows] * self._evolution_mask_np[self._cols]
        counts = shared.sum(axis=1)
        numerators = np.sum(
            shared * np.abs(values[self._rows] - values[self._cols]), axis=1
        )
        return np.divide(
            numerators,
            counts,
            out=np.zeros_like(numerators),
            where=counts > 0.0,
        )

    def _community_influence(self, memberships: np.ndarray) -> EdgeInfluence:
        return community_edge_influence(
            self.instance.adjacency,
            memberships,
            self.instance.epsilon_w,
            self.backend,
            observation_mask=self._evolution_mask,
        )

    @property
    def weights(self) -> EdgeInfluence:
        return self._weights

    @property
    def memberships(self) -> np.ndarray | None:
        return None

    @property
    def initial_memberships(self) -> np.ndarray | None:
        return self._initial_memberships

    def close(self) -> None:
        return None

    def feedback_state_is_stable(self, diagnostics: FeedbackDiagnostics) -> bool:
        del diagnostics
        return False

    def evolve_after_feedback(self, preferences: np.ndarray) -> np.ndarray:
        return self.weights.evolve(preferences)

    @abstractmethod
    def feedback(
        self, preferences: np.ndarray, round_index: int
    ) -> FeedbackDiagnostics:
        pass
