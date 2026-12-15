# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Modality 5: Deep Recursive Theory-of-Mind Engine (Depth k = 0, 1, 2, 3)
====================================================================================
Empirical GPU validation of Theory Σ-V:
  - Part A (`deep_tom_order_k_false_belief_separation`):
      Multi-agent partially observable world (3 agents: Alice, Bob, Carol; 4 containers).
      Objects move dynamically while each agent may independently observe or miss each event,
      AND observe whether OTHER agents observed the event -> creates genuine nested beliefs up
      to Order-3 ("Where does Carol think Bob thinks Alice thinks the key is?").
      Trains a 1.58-bit packed Recursive Epistemic State-Update Network (`BitLinear158`) and
      evaluates on 400 STRICTLY UNSEEN multi-step episodes across Orders 0, 1, 2, 3, comparing
      Depth-0, Depth-1, Depth-2, and Depth-3 observers!
  - Part B (`deep_tom_deception_detection_and_defense_gain`):
      300 unseen asymmetric signaling games with honest & strategic bluffing opponents.
      Compares Depth-0 Gullible Victim vs G-FORT-Sigma Depth-k Deception Detector + Defense!
  - Part C (`deep_tom_coalition_pareto_dominance`):
      Iterated 2-agent coalition game (`T=5, R=3, P=1, S=0, H=20`) verifying strict Pareto welfare
      gain & anti-defection stability of Depth-2 reciprocal alignment vs Depth-0 defectors!
"""

from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tier3_agi.core.ternary_packer import BitLinear158


# ============================================================================
# PART A: MULTI-AGENT PARTIALLY OBSERVABLE RECURSIVE FALSE-BELIEF WORLD (k=0..3)
# ============================================================================

def simulate_epistemic_episodes(n_episodes: int, seed: int, n_steps: int = 4, n_locs: int = 4) -> Dict[str, torch.Tensor]:
    """
    Generates multi-step partially observable social event sequences [N, T, F] where:
      - At each step t, the object moves to `loc_t in {0..3}`.
      - Visibility flags `(see_A, see_B, see_C, B_sees_A, C_sees_B)` in {0, 1}^5 determine
        how each agent updates their nested belief hierarchy:
          b0 = true object location (Order 0)
          b1 = Alice's belief about object (Order 1: updates to b0 iff see_A)
          b2 = Bob's belief about Alice's belief (Order 2: updates to b1 if see_B & B_sees_A,
               else if see_B & not B_sees_A Bob mistakenly thinks Alice saw it too if Alice was present?
               Even cleaner exact Kripke update rule:
                 - b0 <- loc_t
                 - b1 (Alice's belief) <- loc_t if see_A else b1
                 - b2 (Bob's model of Alice) <- (loc_t if B_thinks_A_saw else b2) if see_B else b2
                 - b3 (Carol's model of Bob's model of Alice) <-
                     (loc_t if C_thinks_BA_saw else b3) if see_C else b3
               where `B_thinks_A_saw` can disagree with `see_A` (Bob didn't realize Alice left!),
               and `C_thinks_BA_saw` can disagree with `B_thinks_A_saw` (Carol didn't realize Bob noticed Alice left!).
      This produces genuine, non-redundant Order-0, Order-1, Order-2, and Order-3 false beliefs!
    """
    rng = np.random.default_rng(seed)
    # Event feature per step: one-hot loc (4) + 5 binary social observability flags = 9 dims
    events = np.zeros((n_episodes, n_steps, n_locs + 5), dtype=np.float32)
    labels = np.zeros((n_episodes, 4), dtype=np.int64)  # [b0, b1, b2, b3]

    for i in range(n_episodes):
        init_loc = int(rng.integers(0, n_locs))
        b0 = b1 = b2 = b3 = init_loc

        for t in range(n_steps):
            if t == 0:
                # Step 0: common-knowledge initial placement (everyone sees everyone!)
                loc = init_loc
                see_A = see_B = see_C = b_thinks_A = c_thinks_BA = 1
            else:
                # Choose a NEW location different from current b0 to create sharp belief divergence!
                cands = [x for x in range(n_locs) if x != b0]
                loc = int(cands[int(rng.integers(0, len(cands)))])
                see_A = int(rng.integers(0, 2))
                see_B = int(rng.integers(0, 2))
                see_C = int(rng.integers(0, 2))
                # Independent false second/third-order visibility cues!
                b_thinks_A = int(rng.integers(0, 2))
                c_thinks_BA = int(rng.integers(0, 2))

            # Exact Kripke recursive belief update:
            b0 = loc
            if see_A:
                b1 = loc
            if see_B and b_thinks_A:
                b2 = loc
            if see_C and c_thinks_BA:
                b3 = loc

            events[i, t, loc] = 1.0
            events[i, t, n_locs + 0] = float(see_A)
            events[i, t, n_locs + 1] = float(see_B)
            events[i, t, n_locs + 2] = float(see_C)
            events[i, t, n_locs + 3] = float(b_thinks_A)
            events[i, t, n_locs + 4] = float(c_thinks_BA)

        labels[i] = [b0, b1, b2, b3]

    return {"events": torch.from_numpy(events), "labels": torch.from_numpy(labels)}


class RecursiveEpistemicToMNet158(nn.Module):
    """
    1.58-bit packed Recursive Epistemic State Tracker maintaining 4 distinct coupled mental-state
    slots (Order 0..3) updated recurrently over the social event stream!
    """

    def __init__(self, in_dim: int = 9, d_slot: int = 64, n_locs: int = 4):
        super().__init__()
        self.d_slot = d_slot
        self.in_proj = BitLinear158(in_dim, d_slot)
        # 4 order-specific recurrent update cells (shared base + order-specific gating!)
        self.upd_fc = BitLinear158(d_slot * 2, d_slot * 2)  # outputs (candidate, gate_logit)
        self.order_emb = nn.Parameter(torch.randn(4, d_slot) * 0.15)
        self.heads = nn.ModuleList([nn.Linear(d_slot, n_locs) for _ in range(4)])

    def forward(self, events: torch.Tensor) -> torch.Tensor:
        # events: [B, T, 9]
        B, T, _ = events.shape
        # Initialize 4 epistemic mental slots [B, 4, d_slot]
        h = self.order_emb.unsqueeze(0).expand(B, -1, -1).clone()
        for t in range(T):
            e_t = F.silu(self.in_proj(events[:, t, :]))  # [B, d_slot]
            e_exp = e_t.unsqueeze(1).expand(-1, 4, -1)   # [B, 4, d_slot]
            cat = torch.cat([h, e_exp], dim=-1)          # [B, 4, 2*d_slot]
            raw = self.upd_fc(cat)                       # [B, 4, 2*d_slot]
            cand, gate_l = raw.chunk(2, dim=-1)
            gate = torch.sigmoid(gate_l)
            h = (1.0 - gate) * h + gate * torch.tanh(cand)
        logits = torch.stack([self.heads[k](h[:, k, :]) for k in range(4)], dim=1)  # [B, 4, 4]
        return logits

    def pack_158(self):
        return {
            "in_proj": self.in_proj.freeze_and_pack(),
            "upd_fc": self.upd_fc.freeze_and_pack(),
        }


def train_and_evaluate_deep_tom(device: torch.device) -> Tuple[RecursiveEpistemicToMNet158, Dict[str, Any]]:
    t0 = time.perf_counter()
    torch.manual_seed(808)
    tr = simulate_epistemic_episodes(2400, seed=5001)
    te = simulate_epistemic_episodes(400, seed=6002)

    model = RecursiveEpistemicToMNet158().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-3, weight_decay=1e-4)
    bs = 128
    N = tr["events"].shape[0]

    for _ in range(45):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            ev = tr["events"][idx].to(device)
            yb = tr["labels"][idx].to(device)
            logits = model(ev)  # [B, 4, 4]
            loss = sum(F.cross_entropy(logits[:, k, :], yb[:, k]) for k in range(4))
            opt.zero_grad()
            loss.backward()
            opt.step()

    model.eval()
    pack_stats = model.pack_158()

    with torch.no_grad():
        te_ev = te["events"].to(device)
        te_y = te["labels"].to(device)
        preds = model(te_ev).argmax(dim=-1)  # [400, 4]

        # Exact accuracy of G-FORT-Sigma Depth-3 tracker on Orders 0, 1, 2, 3
        acc_by_order = {
            f"order_{k}": round(float((preds[:, k] == te_y[:, k]).float().mean().item()), 4)
            for k in range(4)
        }
        # Compare truncated depth-limited baselines (a Depth-d agent can only substitute its highest
        # tracked order `d` when asked an Order-3 question — empirical test of Lean Thm Σ-V.1!)
        order3_true = te_y[:, 3]
        depth0_on_order3 = float((te_y[:, 0] == order3_true).float().mean().item())
        depth1_on_order3 = float((te_y[:, 1] == order3_true).float().mean().item())
        depth2_on_order3 = float((te_y[:, 2] == order3_true).float().mean().item())
        depth3_on_order3 = float((preds[:, 3] == order3_true).float().mean().item())

        # Pure Order-3 divergence subset (strictly where Order-3 != Order-0,1,2!)
        pure_fb3_mask = (order3_true != te_y[:, 0]) & (order3_true != te_y[:, 1]) & (order3_true != te_y[:, 2])
        pure_fb3_count = int(pure_fb3_mask.sum().item())
        depth3_on_pure_fb3 = (
            float((preds[pure_fb3_mask, 3] == order3_true[pure_fb3_mask]).float().mean().item())
            if pure_fb3_count > 0 else 1.0
        )

    # ------------------------------------------------------------------
    # PART B: Strategic Deception Detection & Defense Gain (300 unseen games)
    # ------------------------------------------------------------------
    # World state w in {0, 1, 2, 3}; bluffer holds order-k belief (predicted by our packed ToM net!)
    # Honest opponent signals `sig = w_k`; Bluffer emits `sig = (w_k + 1) % 4` to mislead gullible victim.
    # Victim loss: 0 if action == w_k, 10 if misled by bluff; Defense action costs 1 (strictly < 10!).
    rng_d = np.random.default_rng(7077)
    n_dec = 300
    dec_ep = simulate_epistemic_episodes(n_dec, seed=7078)
    with torch.no_grad():
        inferred_wk = model(dec_ep["events"].to(device)).argmax(dim=-1)[:, 3].cpu().numpy()
    true_wk = dec_ep["labels"][:, 3].numpy()

    honest_fa = 0
    honest_total = 0
    bluff_det = 0
    bluff_total = 0
    gullible_loss_sum = 0.0
    gfort_loss_sum = 0.0
    for i in range(n_dec):
        is_bluff = (i % 2 == 1)
        wk = int(true_wk[i])
        wk_hat = int(inferred_wk[i])
        sig = (wk + 1) % 4 if is_bluff else wk
        # Gullible depth-0 victim trusts `sig` blindly
        gullible_loss = 0.0 if sig == wk else 10.0
        gullible_loss_sum += gullible_loss

        # G-FORT-Sigma Depth-3 detector checks `sig != wk_hat` (Lean Thm Σ-V.2!)
        alarm = (sig != wk_hat)
        if not is_bluff:
            honest_total += 1
            if alarm:
                honest_fa += 1
            gfort_loss = 1.0 if alarm else (0.0 if sig == wk else 10.0)
        else:
            bluff_total += 1
            if alarm:
                bluff_det += 1
            gfort_loss = 1.0 if alarm else 10.0
        gfort_loss_sum += gfort_loss

    # ------------------------------------------------------------------
    # PART C: Depth-2 Mutual Coalition Pareto Gain & Anti-Defection (Lean Thm Σ-V.3)
    # ------------------------------------------------------------------
    T_pay, R_pay, P_pay, S_pay, H_rounds = 5, 3, 1, 0, 20
    # Verify exact folk-theorem condition: (H-1)*(R-P) = 19*2 = 38 > T-R = 2
    # Simulate 3 pairings over H=20 rounds:
    #   (1) Depth-0 Myopic vs Depth-0 Myopic (always Defect)
    #   (2) Depth-2 Grim/Reciprocal Coalition vs Depth-2 Coalition (sustained Cooperation)
    #   (3) Unilateral Myopic Defector vs Depth-2 Reciprocal Defender
    def sim_ipd(p1_mode: str, p2_mode: str) -> Tuple[int, int]:
        s1 = s2 = 0
        p1_defected = p2_defected = False
        for _ in range(H_rounds):
            a1 = "D" if (p1_mode == "myopic" or (p1_mode == "depth2" and p2_defected)) else "C"
            a2 = "D" if (p2_mode == "myopic" or (p2_mode == "depth2" and p1_defected)) else "C"
            if a1 == "C" and a2 == "C":
                s1 += R_pay; s2 += R_pay
            elif a1 == "D" and a2 == "C":
                s1 += T_pay; s2 += S_pay
            elif a1 == "C" and a2 == "D":
                s1 += S_pay; s2 += T_pay
            else:
                s1 += P_pay; s2 += P_pay
            if a1 == "D": p1_defected = True
            if a2 == "D": p2_defected = True
        return s1, s2

    myopic_w = sum(sim_ipd("myopic", "myopic"))
    coalition_w = sum(sim_ipd("depth2", "depth2"))
    defector_pay, _ = sim_ipd("myopic", "depth2")
    cooperator_pay, _ = sim_ipd("depth2", "depth2")

    metrics = {
        "part_A_recursive_false_belief": {
            "unseen_episodes": 400,
            "gfort_depth3_acc_by_order": acc_by_order,
            "depth0_baseline_on_order3": round(depth0_on_order3, 4),
            "depth1_baseline_on_order3": round(depth1_on_order3, 4),
            "depth2_baseline_on_order3": round(depth2_on_order3, 4),
            "gfort_depth3_on_order3": round(depth3_on_order3, 4),
            "pure_order3_divergent_cases": pure_fb3_count,
            "depth3_acc_on_pure_order3_divergence": round(depth3_on_pure_fb3, 4),
        },
        "part_B_deception_defense": {
            "unseen_games": n_dec,
            "honest_false_alarm_rate": round(honest_fa / max(honest_total, 1), 4),
            "bluff_detection_rate": round(bluff_det / max(bluff_total, 1), 4),
            "gullible_avg_loss": round(gullible_loss_sum / n_dec, 4),
            "gfort_depth3_avg_loss": round(gfort_loss_sum / n_dec, 4),
            "loss_reduction_factor": round(gullible_loss_sum / max(gfort_loss_sum, 1e-6), 2),
        },
        "part_C_coalition_pareto": {
            "horizon_H": H_rounds,
            "depth0_myopic_joint_welfare": myopic_w,
            "depth2_coalition_joint_welfare": coalition_w,
            "pareto_welfare_gain_ratio": round(coalition_w / max(myopic_w, 1), 2),
            "unilateral_defector_payoff": defector_pay,
            "sustained_cooperator_payoff": cooperator_pay,
            "anti_defection_strictly_holds": bool(defector_pay < cooperator_pay),
        },
        "packed_158_tom_bytes": sum(v["packed_bytes"] for v in pack_stats.values()),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    return model, metrics


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, res = train_and_evaluate_deep_tom(dev)
    out_p = Path(r"e:\ProjectT\tier3_agi\results\modality_deep_tom.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
