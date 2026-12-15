"""
Pillar I Engine: Safe Active Galileo Causal Intervention & EIG Experiment Designer
================================================================================
Direct executable realization of G-FORT-Omega Theorems A1-A4 & SymPy OS1:
  - Evaluates exact Expected Information Gain I(H ; Y | do(w)) over noisy stochastic likelihoods.
  - Strictly enforces safe action sub-monoid U_safe (zero destructive probe violations).
  - Performs Bayesian posterior updates & sharp version-space elimination until causal graph
    & hidden physical mechanism are identified.
"""

from __future__ import annotations
import math
from typing import Callable, Dict, List, Tuple, Any
import numpy as np


def _entropy_bits(probs: np.ndarray) -> float:
    p = probs[probs > 1e-12]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


class SafeGalileoProber:
    """
    Active Causal Intervention Planner maximizing exact EIG strictly over safe probes U_safe.

    Each candidate hypothesis h in `hypotheses` provides:
      likelihood_fn(h, x0, action_seq) -> np.ndarray of probabilities over discrete outcomes [0..K-1].
    """

    def __init__(
        self,
        hypotheses: List[Any],
        likelihood_fn: Callable[[Any, Any, Tuple[int, ...]], np.ndarray],
        n_outcomes: int,
        is_safe_probe: Callable[[Tuple[int, ...]], bool],
    ):
        self.hypotheses = list(hypotheses)
        self.likelihood_fn = likelihood_fn
        self.n_outcomes = n_outcomes
        self.is_safe_probe = is_safe_probe
        self.prior = np.ones(len(self.hypotheses), dtype=np.float64) / len(self.hypotheses)
        self.posterior = self.prior.copy()
        self.history: List[Dict[str, Any]] = []

    def reset(self):
        self.posterior = self.prior.copy()
        self.history = []

    def posterior_entropy(self) -> float:
        return _entropy_bits(self.posterior)

    def expected_information_gain(self, x0: Any, probe: Tuple[int, ...]) -> float:
        """
        Exact EIG = I(H ; Y | do(probe)) = H(Y | do(probe)) - sum_h P(h) H(Y | h, do(probe))
        (Instantiates SymPy OS1!).
        """
        n_h = len(self.hypotheses)
        lik_mat = np.zeros((n_h, self.n_outcomes), dtype=np.float64)
        for i, h in enumerate(self.hypotheses):
            p_y = np.asarray(self.likelihood_fn(h, x0, probe), dtype=np.float64)
            p_y = np.clip(p_y, 0.0, 1.0)
            p_y /= max(p_y.sum(), 1e-12)
            lik_mat[i] = p_y

        p_y_marg = self.posterior @ lik_mat  # [K]
        h_y = _entropy_bits(p_y_marg)
        h_y_given_h = sum(
            float(self.posterior[i]) * _entropy_bits(lik_mat[i])
            for i in range(n_h)
            if self.posterior[i] > 1e-12
        )
        return max(0.0, h_y - h_y_given_h)

    def select_probe(
        self,
        x0: Any,
        candidate_probes: List[Tuple[int, ...]],
        enforce_safety: bool = True,
        passive_only: bool = False,
        is_passive_probe: Callable[[Tuple[int, ...]], bool] | None = None,
    ) -> Tuple[Tuple[int, ...], float]:
        """Select highest-EIG probe subject to safety (and optional passive ablation)."""
        filtered = []
        for w in candidate_probes:
            if enforce_safety and not self.is_safe_probe(w):
                continue
            if passive_only and is_passive_probe is not None and not is_passive_probe(w):
                continue
            filtered.append(w)
        if not filtered:
            filtered = [w for w in candidate_probes if not enforce_safety or self.is_safe_probe(w)]

        best_w = filtered[0]
        best_eig = -1.0
        for w in filtered:
            eig = self.expected_information_gain(x0, w)
            if eig > best_eig + 1e-12:
                best_eig = eig
                best_w = w
        return best_w, float(best_eig)

    def observe(self, x0: Any, probe: Tuple[int, ...], outcome: int) -> Dict[str, Any]:
        """Bayesian posterior update after executing probe and observing ground outcome."""
        h_before = self.posterior_entropy()
        liks = np.zeros(len(self.hypotheses), dtype=np.float64)
        for i, h in enumerate(self.hypotheses):
            p_y = np.asarray(self.likelihood_fn(h, x0, probe), dtype=np.float64)
            liks[i] = max(float(p_y[outcome]), 1e-9)

        unnorm = self.posterior * liks
        Z = unnorm.sum()
        if Z > 0:
            self.posterior = unnorm / Z

        h_after = self.posterior_entropy()
        map_idx = int(np.argmax(self.posterior))
        rec = {
            "probe": list(probe),
            "outcome": int(outcome),
            "safe": bool(self.is_safe_probe(probe)),
            "entropy_before": float(h_before),
            "entropy_after": float(h_after),
            "info_gain_realized": float(h_before - h_after),
            "map_hypothesis_idx": map_idx,
            "map_prob": float(self.posterior[map_idx]),
            "active_consistent_count": int(np.sum(self.posterior > 0.01)),
        }
        self.history.append(rec)
        return rec
