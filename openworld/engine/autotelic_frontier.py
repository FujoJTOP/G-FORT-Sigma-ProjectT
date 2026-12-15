"""
Pillar IV Engine: Noisy-TV-Immune Autotelic Frontier Goal Generator
===================================================================
Direct realization of G-FORT-Omega Theorems G1, G2, G3 & SymPy OS3:
  - Scores candidate open-world tasks/rooms STRICTLY by empirical G-FORT Lyapunov Compression Gain:
        Gain(room) = max(0, L_before(room) - L_after_shadow(room))
    where L = R_val_bits + lambda_mdl * Delta_Complexity.
  - Immune to high-entropy unlearnable Noisy-TV traps (where CMI(Y; eta) == 0 => Gain == 0)
    AND escapes already-mastered trivial rooms (where R_val == 0 => Gain == 0),
    autonomously focusing compute exclusively on genuinely learnable structured frontiers!
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np


@dataclass
class RoomProbeStats:
    room_id: str
    room_type: str  # Only for post-hoc audit, NEVER inspected by scheduler!
    raw_entropy_bits: float
    L_before: float
    L_after_shadow: float
    compression_gain: float
    mastered: bool


class AutotelicFrontierScheduler:
    """
    Compares two completely blind schedulers (zero access to `room_type`!):
      - `mode="gfort_gain"`: picks argmax_r compression_gain(r) (with tau threshold & cooldown).
      - `mode="raw_entropy"`: naive curiosity baseline picking argmax_r raw_entropy_bits(r)
        (demonstrating the exact Noisy-TV Trap proved in Theorem G1!).
    """

    def __init__(self, mode: str = "gfort_gain", tau_min_gain: float = 0.05):
        assert mode in ("gfort_gain", "raw_entropy")
        self.mode = mode
        self.tau_min_gain = tau_min_gain
        self.visit_counts: Dict[str, int] = {}
        self.selection_trace: List[Dict[str, object]] = []

    def select_next_room(self, probe_stats: List[RoomProbeStats]) -> RoomProbeStats | None:
        if not probe_stats:
            return None

        if self.mode == "raw_entropy":
            # Naive curiosity: pick highest raw prediction entropy (unaware of compressibility!)
            # Slight visit tie-breaker only among equal entropies
            chosen = max(
                probe_stats,
                key=lambda s: (round(s.raw_entropy_bits, 4), -self.visit_counts.get(s.room_id, 0)),
            )
        else:
            # G-FORT-Omega Compression Gain (Theorem G1/G2): strictly prefer positive gain >= tau!
            viable = [s for s in probe_stats if s.compression_gain >= self.tau_min_gain and not s.mastered]
            if not viable:
                return None  # All learnable frontiers exhausted (Theorem G3 finite exhaustion!)
            chosen = max(viable, key=lambda s: s.compression_gain)

        self.visit_counts[chosen.room_id] = self.visit_counts.get(chosen.room_id, 0) + 1
        self.selection_trace.append({
            "room_id": chosen.room_id,
            "room_type_audit": chosen.room_type,
            "raw_entropy_bits": round(chosen.raw_entropy_bits, 4),
            "compression_gain": round(chosen.compression_gain, 4),
        })
        return chosen
