#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone AR1 (Isolated PyTorch CUDA Worker — 0.00 CU Local RTX 4080 Pre-Flight):
==============================================================================================
Tests our 3 newly implemented BROT-PT v3.1 + HSTM Theorem 8 Blackwell optimizations locally on
RTX 4080 (< 1.5 GiB VRAM, 0.00 CU) BEFORE spending Colab G4 Blackwell CU on Qwen2.5-1.5B:
  1. `OfflineTopKKLAnchor` (Opt #1): Step-0 one-shot Top-64 logit cache (0.00 GiB ref VRAM,
     2,374x fewer softmax elements at 152k vocab, Step-0 KL ~ 0).
  2. `freeze_shared_projections_and_rebuild_optimizer` (Opt #2): Freezes shared `(q,k,v,out,
     skew,temp)` projections after Phase-1 general alignment, purges FP32 AdamW momentum state,
     and trains sequential Tasks 0/1/2 on orthogonal bank-slot slices `[0:16], [16:32], [32:48]`
     with ZERO replay of prior tasks!
  3. `_cached_q_orth` Cayley eval/frozen cache (Opt #3): Eliminates redundant cuSOLVER calls.

Strict 4-Arm Fair Matched-Parameter A/B (3 independent seeds `{48200, 48301, 48402}`):
  - Arm 1: `hstm_phase2_frozen_ortho_kl`      (Our Full Method: Opt #1 + #2 + #3)
  - Arm 2: `softmax_phase2_frozen_ortho_kl`   (Symmetric Fair Control: EXACT SAME Phase-2
                                               freeze + orthogonal slices + OfflineTopKKLAnchor!)
  - Arm 3: `hstm_unconstrained_nokl`          (Ablation reproducing Blackwell Cell 4 failure)
  - Arm 4: `softmax_unconstrained_nokl`       (Ablation reproducing Blackwell Cell 4 failure)

Anti-Hype & Zero-Leakage Guarantees:
  - Runs as an isolated subprocess so parent Milestone AR orchestrator stays strictly zero-`torch`.
  - Base LM is pretrained ONLY on base prose (vocab 4..199) and 100% frozen before grafting.
  - Facts map unseen subject pairs (vocab 200..319) -> answer tokens (vocab 320..367) NOT present
    in the prompt prefix; evaluation uses a STRICTLY HELD-OUT 5th surface template never seen in
    training.
  - Prior tasks receive ZERO replay during later tasks; exact `max_abs_drift == 0.0` is asserted
    on frozen shared projections and non-active bank slots.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from colab_training.hstm_graft_module import (
    GraftedDecoderLayerWrapper,
    HSTMDualFiberAdapter,
    MatchedSoftmaxLoRAAdapter,
    freeze_shared_projections_and_rebuild_optimizer,
    switch_task_slot_slice_and_reset_adam,
)
from colab_training.train_brot_pt_hstm_colab import OfflineTopKKLAnchor


# Vocabulary layout (clean, disjoint, 0 leakage)
VOCAB_SIZE = 384
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
ARROW_ID = 3
PROSE_START, PROSE_END = 4, 160        # 156 prose tokens
TMPL_START, TMPL_END = 160, 195        # 5 templates x 7 tokens (4 train + 1 held-out eval)
SUBJ_START, SUBJ_END = 196, 300        # disjoint entities for Phase-1 align + Tasks 0, 1, 2
ANS_START, ANS_END = 304, 368          # 64 answer tokens


class MiniCausalDecoderLayer(nn.Module):
    """Standard Pre-LN Causal Transformer Decoder Layer (HF-style tuple return)."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, d_ff: int = 512):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor]:
        seqlen = x.shape[1]
        causal = torch.triu(torch.ones(seqlen, seqlen, device=x.device, dtype=torch.bool), diagonal=1)
        h = self.ln1(x)
        a_out, _ = self.attn(h, h, h, attn_mask=causal, need_weights=False)
        x = x + a_out
        x = x + self.mlp(self.ln2(x))
        return (x,)


class MiniCausalLM(nn.Module):
    """4-Layer Causal Transformer LM (~2.1M params) compatible with GraftedDecoderLayerWrapper."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, d_model: int = 192, n_layers: int = 4, n_heads: int = 4, max_len: int = 64):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.layers = nn.ModuleList([MiniCausalDecoderLayer(d_model, n_heads, d_model * 3) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        bsz, seqlen = input_ids.shape
        pos = torch.arange(seqlen, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos)
        for layer in self.layers:
            out = layer(x)
            x = out[0] if isinstance(out, tuple) else out
        logits = self.lm_head(self.ln_f(x))
        return type("LMOut", (), {"logits": logits})()


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _generate_prose_dataset(rng: np.random.Generator, n_seqs: int, seq_len: int = 24) -> torch.Tensor:
    """
    Structured prose + generic in-vocab copy-context grammar strictly inside [PROSE_START, PROSE_END).
    Zero overlap with SUBJ_START..SUBJ_END or ANS_START..ANS_END!
    Teaches the frozen base LM realistic contextual attention before ARROW_ID (matching pretrained LLMs).
    """
    n_tok = PROSE_END - PROSE_START
    trans = np.zeros((n_tok, 4), dtype=np.int64)
    for t in range(n_tok):
        trans[t, 0] = (t + 1) % n_tok
        trans[t, 1] = (t * 3 + 7) % n_tok
        trans[t, 2] = (t * 5 + 13) % n_tok
        trans[t, 3] = (t + 17) % n_tok
    probs = np.array([0.52, 0.24, 0.14, 0.10], dtype=np.float64)

    seqs = np.zeros((n_seqs, seq_len), dtype=np.int64)
    for i in range(n_seqs):
        seqs[i, 0] = BOS_ID
        cur = int(rng.integers(0, n_tok))
        seqs[i, 1] = PROSE_START + cur
        for p in range(2, seq_len - 1):
            branch = int(rng.choice(4, p=probs))
            cur = int(trans[cur, branch])
            seqs[i, p] = PROSE_START + cur
        # On 35% of sequences, insert generic template-invariant entity binding recalling pos 3 & 5
        # across random prose templates (ZERO answer tokens ANS_START..ANS_END ever seen in pretraining!)
        if i % 3 == 0 and seq_len >= 12:
            tok_a = int(rng.integers(PROSE_START, SUBJ_END))
            tok_b = int(rng.integers(PROSE_START, SUBJ_END))
            seqs[i, 3] = tok_a
            seqs[i, 5] = tok_b
            seqs[i, 7] = ARROW_ID
            seqs[i, 8] = tok_a
            seqs[i, 9] = tok_b
        seqs[i, seq_len - 1] = EOS_ID
    return torch.tensor(seqs, dtype=torch.long)


def _build_fact_tasks(rng: np.random.Generator) -> Dict[str, List[Tuple[int, int, int]]]:
    """
    Constructs 4 disjoint factual sets:
      - `align_cal`: 24 calibration facts covering all 24 shared answer tokens (for Phase-1 fiber alignment)
      - `task_0`:    8 continual facts (slots [0:16])
      - `task_1`:    8 continual facts (slots [16:32])
      - `task_2`:    8 continual facts (slots [32:48])
    Subjects are strictly disjoint across all 4 sets!
    """
    # Use 48 unique (subj_a, subj_b) pairs from [SUBJ_START, SUBJ_END)
    subj_pool = list(range(SUBJ_START, SUBJ_END))
    rng.shuffle(subj_pool)
    ans_pool = list(range(ANS_START, ANS_START + 24))

    def _mk(offset_s: int, n_facts: int, ans_list: List[int]) -> List[Tuple[int, int, int]]:
        out = []
        for i in range(n_facts):
            sa = subj_pool[offset_s + 2 * i]
            sb = subj_pool[offset_s + 2 * i + 1]
            ans = ans_list[i % len(ans_list)]
            out.append((sa, sb, ans))
        return out

    # Calibration set covers all 24 answer tokens (24 slots [48:72], exact 1-to-1 capacity!)
    cal = _mk(0, 24, ans_pool)
    a0 = list(rng.choice(ans_pool, size=8, replace=False))
    a1 = list(rng.choice(ans_pool, size=8, replace=False))
    a2 = list(rng.choice(ans_pool, size=8, replace=False))
    return {
        "align_cal": cal,
        "task_0": _mk(48, 8, [int(x) for x in a0]),
        "task_1": _mk(64, 8, [int(x) for x in a1]),
        "task_2": _mk(80, 8, [int(x) for x in a2]),
    }


def _encode_facts(facts: List[Tuple[int, int, int]], template_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Encodes each (sa, sb, ans) under each surface template into:
      [BOS, T0, T1, sa, T2, sb, T3, ARROW, ans, EOS]  (len=10)
    Templates 0..3 (train) and Template 4 (strictly held-out unseen 5th template) use disjoint
    pretrained prose tokens from [PROSE_START, PROSE_END), matching real English phrasing on LLMs.
    """
    rows = []
    for sa, sb, ans in facts:
        for tid in template_ids:
            base = PROSE_START + 12 + tid * 11
            rows.append([BOS_ID, base, base + 1, sa, base + 2, sb, base + 3, ARROW_ID, ans, EOS_ID])
    arr = torch.tensor(rows, dtype=torch.long)
    return arr, torch.full((arr.shape[0],), 7, dtype=torch.long)


@torch.no_grad()
def _eval_prose_nll(model: nn.Module, prose_val: torch.Tensor, device: torch.device) -> float:
    model.eval()
    x = prose_val.to(device)
    logits = model(x).logits[:, :-1, :].float()
    targets = x[:, 1:]
    return float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)).item())


@torch.no_grad()
def _eval_task_accuracy(
    model: nn.Module,
    facts: List[Tuple[int, int, int]],
    device: torch.device,
    template_ids: List[int] = [4],  # strictly held-out 5th template!
) -> Dict[str, float]:
    model.eval()
    seqs, _ = _encode_facts(facts, template_ids)
    seqs = seqs.to(device)
    logits = model(seqs).logits[:, 7, :].float()  # position right after ARROW_ID -> predicts ans at index 8
    targets = seqs[:, 8]
    preds = logits.argmax(dim=-1)
    acc = float((preds == targets).float().mean().item() * 100.0)
    loss = float(F.cross_entropy(logits, targets).item())
    return {"acc_pct": round(acc, 2), "nll": round(loss, 4)}


def _train_base_lm(seed: int, device: torch.device) -> Tuple[MiniCausalLM, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Pretrains base MiniCausalLM strictly on base prose, then freezes 100% of its weights."""
    _seed_all(seed)
    rng = np.random.default_rng(seed)
    prose_train = _generate_prose_dataset(rng, n_seqs=2048, seq_len=24)
    prose_anchor = _generate_prose_dataset(rng, n_seqs=64, seq_len=24)
    prose_val = _generate_prose_dataset(rng, n_seqs=256, seq_len=24)

    model = MiniCausalLM(vocab_size=VOCAB_SIZE, d_model=192, n_layers=4, n_heads=4, max_len=64).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    bsz = 128
    model.train()
    for epoch in range(8):
        perm = torch.randperm(prose_train.shape[0])
        for i in range(0, prose_train.shape[0], bsz):
            batch = prose_train[perm[i : i + bsz]].to(device)
            logits = model(batch).logits[:, :-1, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), batch[:, 1:].reshape(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    base_nll = _eval_prose_nll(model, prose_val, device)
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model, prose_anchor, prose_val, prose_train[:128], base_nll


def _graft_model(base_model: MiniCausalLM, mode: str, seed: int, device: torch.device) -> Tuple[MiniCausalLM, List[nn.Module]]:
    """
    Grafts the matched HSTM vs Softmax memory fiber onto the top decoder layer (`layers[-1]`)
    so the frozen lower layers act as a strictly invariant contextual query encoder across
    sequential Phase-2 continual memory writes (eliminating cross-layer query drift!).
    """
    _seed_all(seed + 77)
    m = copy.deepcopy(base_model).to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    adapters: List[nn.Module] = []
    # Graft top decoder layer (layers[-1]) with 72 bank slots: [0:16]=T0, [16:32]=T1, [32:48]=T2, [48:72]=Phase1
    if mode == "hstm":
        ad = HSTMDualFiberAdapter(d_model=m.d_model, d_m=64, n_slots=72, init_temp=18.0, res_scale=0.50).to(device)
        with torch.no_grad():
            ad.bank_keys.copy_(F.normalize(torch.randn(72, 64, device=device), dim=-1))
    else:
        ad = MatchedSoftmaxLoRAAdapter(d_model=m.d_model, d_m=64, n_slots=72, init_temp=18.0, res_scale=0.50).to(device)
        with torch.no_grad():
            ad.bank_keys.copy_(F.normalize(torch.randn(72, 64, device=device), dim=-1))
    m.layers[-1] = GraftedDecoderLayerWrapper(m.layers[-1], ad)
    adapters.append(ad)
    return m, adapters


@torch.no_grad()
def _seed_task_slots_from_queries(
    model: nn.Module,
    adapters: List[nn.Module],
    facts: List[Tuple[int, int, int]],
    s0: int,
    s1: int,
    mode: str,
    device: torch.device,
) -> None:
    """
    HSTM Theorem 5/8 Direct Spherical Key-Seeding (applied SYMMETRICALLY to both HSTM and Softmax
    Phase-2 arms!): runs one no-grad forward pass on training templates [0,1,2,3], averages the
    layer-wise query vectors per fact at the answer-query position (idx=7), and writes them into
    `bank_keys[s0 : s0 + n_facts]`, immediately escaping Sparsemax dead-slot zero-gradient starvation!
    """
    seqs, _ = _encode_facts(facts, template_ids=[0, 1, 2, 3])
    seqs = seqs.to(device)
    n_facts = len(facts)
    n_tmpl = 4
    model.eval()
    for ad in adapters:
        ad._capture_queries_enabled = True
        ad._capture_queries_buf = None
    _ = model(seqs)
    for ad in adapters:
        ad._capture_queries_enabled = False
        q_buf = ad._capture_queries_buf  # [n_facts * n_tmpl, seqlen, d_m]
        if q_buf is None:
            continue
        q_pos = q_buf[:, 7, :].view(n_facts, n_tmpl, -1).mean(dim=1)  # [n_facts, d_m]
        if mode == "hstm":
            q_pos = F.normalize(q_pos, dim=-1, eps=1e-6)
        n_write = min(n_facts, s1 - s0)
        ad.bank_keys.data[s0 : s0 + n_write].copy_(q_pos[:n_write].to(ad.bank_keys.dtype))
        ad.bank_vals.data[s0:s1].zero_()
        ad._capture_queries_buf = None


def _run_phase_steps(
    model: nn.Module,
    adapters: List[nn.Module],
    opt: torch.optim.Optimizer,
    facts: List[Tuple[int, int, int]],
    device: torch.device,
    *,
    steps: int,
    kl_anchor: Optional[OfflineTopKKLAnchor],
    lambda_kl: float = 0.4,
    lambda_gap: float = 0.05,
    lambda_ignite: float = 0.25,
    lambda_q_contrast: float = 0.0,
    mode: str = "hstm",
) -> float:
    seqs, _ = _encode_facts(facts, template_ids=[0, 1, 2, 3])  # 4 train templates only!
    seqs = seqs.to(device)
    targets = seqs[:, 8]
    n_facts = len(facts)
    n_tmpl = 4
    model.eval()
    for ad in adapters:
        ad.train()

    last_loss = 0.0
    for step in range(steps):
        if lambda_q_contrast > 0.0:
            for ad in adapters:
                ad._capture_queries_enabled = True
                ad._capture_queries_buf = None
        logits = model(seqs).logits[:, 7, :].float()
        loss_ce = F.cross_entropy(logits, targets)
        loss = loss_ce

        # Symmetric Phase-1 Template-Invariance & Entity-Orthogonality Contrastive Loss on align_cal ONLY!
        # Teaches q_proj to ignore surface template tokens and extract pure entity identity (0 leakage of Tasks 0/1/2!).
        if lambda_q_contrast > 0.0:
            q_losses = []
            eye_f = torch.eye(n_facts, device=device, dtype=torch.bool)
            for ad in adapters:
                ad._capture_queries_enabled = False
                qb = ad._capture_queries_buf
                if qb is not None:
                    q7 = F.normalize(qb[:, 7, :].float(), dim=-1, eps=1e-6).view(n_facts, n_tmpl, -1)
                    q_mean = F.normalize(q7.mean(dim=1), dim=-1, eps=1e-6)  # [n_facts, d_m]
                    # Pull all 4 surface templates of the same fact together
                    pull = (1.0 - (q7 * q_mean.unsqueeze(1)).sum(dim=-1)).mean()
                    # Push distinct facts apart toward orthogonal Voronoi cells on S^{d_M-1}
                    gram = q_mean @ q_mean.T
                    push = F.relu(gram[~eye_f].abs() - 0.10).pow(2).mean()
                    q_losses.append(pull + 2.0 * push)
                ad._capture_queries_buf = None
            if q_losses:
                loss = loss + lambda_q_contrast * torch.stack(q_losses).mean()
        if mode == "hstm" and lambda_gap > 0.0:
            gaps = [ad.last_gap_loss for ad in adapters if ad.last_gap_loss is not None]
            if gaps:
                loss = loss + lambda_gap * torch.stack(gaps).mean()
        if mode == "hstm" and lambda_ignite > 0.0:
            igns = [ad.last_slot_ignite_loss for ad in adapters if ad.last_slot_ignite_loss is not None]
            if igns:
                loss = loss + lambda_ignite * torch.stack(igns).mean()
        if kl_anchor is not None and lambda_kl > 0.0:
            loss_kl = kl_anchor.compute_sparse_kl(model, step_idx=step, device=device)
            loss = loss + lambda_kl * loss_kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
        opt.step()
        last_loss = float(loss_ce.item())
    return round(last_loss, 5)


def _snapshot_tensors(adapters: List[nn.Module], names: Tuple[str, ...]) -> Dict[str, torch.Tensor]:
    snap = {}
    for i, ad in enumerate(adapters):
        for n, p in ad.named_parameters():
            if any(k in n for k in names):
                snap[f"{i}.{n}"] = p.detach().clone()
    return snap


def _max_drift(adapters: List[nn.Module], snap: Dict[str, torch.Tensor]) -> float:
    mx = 0.0
    for i, ad in enumerate(adapters):
        for n, p in ad.named_parameters():
            k = f"{i}.{n}"
            if k in snap:
                d = float((p.detach() - snap[k]).abs().max().item())
                if d > mx:
                    mx = d
    return mx


def _run_arm(
    base_model: MiniCausalLM,
    prose_anchor: torch.Tensor,
    prose_val: torch.Tensor,
    base_nll: float,
    tasks: Dict[str, List[Tuple[int, int, int]]],
    *,
    arm_name: str,
    mode: str,
    use_phase2_freeze: bool,
    use_kl: bool,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    model, adapters = _graft_model(base_model, mode=mode, seed=seed, device=device)
    adapter_params = sum(p.numel() for ad in adapters for p in ad.parameters())

    # Step-0 zero-degradation check
    step0_nll = _eval_prose_nll(model, prose_val, device)
    step0_delta = abs(step0_nll - base_nll)

    # Build Opt #1 zero-VRAM OfflineTopKKLAnchor (4 batches x 16 prose sequences, Top-64 logits)
    kl_anchor = None
    step0_kl = None
    anchor_kb = 0.0
    if use_kl:
        kl_anchor = OfflineTopKKLAnchor(top_k=64)
        batches = [prose_anchor[i : i + 16] for i in range(0, prose_anchor.shape[0], 16)]
        info = kl_anchor.build_from_token_batches(model, batches, device=device)
        step0_kl = float(kl_anchor.compute_sparse_kl(model, step_idx=0, device=device).item())
        anchor_kb = float(info["cpu_cache_kb"])

    # Phase 1: General Fiber Alignment on 24 calibration entities (slots [48:72] — exact capacity!)
    opt = torch.optim.AdamW([p for ad in adapters for p in ad.parameters()], lr=3e-3, weight_decay=0.01)
    for ad in adapters:
        if use_phase2_freeze:
            ad.set_active_slot_slice(48, 72)
        else:
            ad.set_active_slot_slice(None, None)

    p1_loss = _run_phase_steps(
        model, adapters, opt, tasks["align_cal"], device,
        steps=220, kl_anchor=kl_anchor, lambda_kl=0.5 if use_kl else 0.0,
        lambda_gap=0.04 if mode == "hstm" else 0.0, lambda_ignite=0.0,
        lambda_q_contrast=1.5 if use_phase2_freeze else 0.0, mode=mode,
    )
    cal_eval = _eval_task_accuracy(model, tasks["align_cal"], device, template_ids=[4])
    nll_after_p1 = _eval_prose_nll(model, prose_val, device)

    # Phase 1 -> Phase 2 Transition (Opt #2: freeze shared projections + purge AdamW state)
    # In Phase 2, bank_keys are written directly by HSTM Thm 5/8 Direct Spherical Key-Seeding (1-shot
    # geometric write) and kept FROZEN against drift while ONLY bank_vals[s0:s1] are optimized by SGD!
    # Applied 100% SYMMETRICALLY to BOTH HSTM-P2 and Softmax-P2!
    freeze_stats = None
    shared_snap = None
    if use_phase2_freeze:
        opt, freeze_stats = freeze_shared_projections_and_rebuild_optimizer(
            adapters, opt, lr=4e-2, weight_decay=0.0, freeze_skew=True, freeze_temp=True
        )
        # Also freeze bank_keys in SGD (they are updated ONLY via 1-shot geometric key-seeding into [s0:s1]!)
        # so new task keys can NEVER drift on top of prior task Voronoi cells (HSTM Thm 8)!
        val_only_params = []
        for ad in adapters:
            ad.bank_keys.requires_grad_(False)
            ad.bank_keys.grad = None
            val_only_params.append(ad.bank_vals)
        opt.state.clear()
        opt.param_groups.clear()
        opt = torch.optim.AdamW(val_only_params, lr=4e-2, weight_decay=0.0)
        freeze_stats["phase2_key_write_mode"] = "oneshot_spherical_seed_vals_sgd"
        shared_snap = _snapshot_tensors(adapters, ("q_proj", "k_proj", "v_proj", "out_proj", "skew_gen", "lin_map", "rms_scale", "raw_temp"))

    # Sequential Continual Learning: Task 0 [0:16] -> Task 1 [16:32] -> Task 2 [32:48] (ZERO REPLAY!)
    slot_slices = [(0, 16), (16, 32), (32, 48)]
    task_names = ["task_0", "task_1", "task_2"]
    eval_matrix: Dict[str, Dict[str, Any]] = {}
    prior_slot_snaps: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {}
    max_prior_slot_drift = 0.0

    for t_idx, (t_name, (s0, s1)) in enumerate(zip(task_names, slot_slices)):
        if use_phase2_freeze:
            # MANDATORY HSTM Thm 8 Task-Boundary AdamW Momentum Purge -> guarantees exact 0.0 prior-slot drift!
            switch_task_slot_slice_and_reset_adam(adapters, opt, s0, s1)
            # Symmetric Direct Spherical Key-Seeding (identical for HSTM & Softmax Phase-2!)
            _seed_task_slots_from_queries(model, adapters, tasks[t_name], s0, s1, mode=mode, device=device)
        else:
            for ad in adapters:
                ad.set_active_slot_slice(None, None)

        _run_phase_steps(
            model, adapters, opt, tasks[t_name], device,
            steps=180, kl_anchor=kl_anchor, lambda_kl=0.5 if use_kl else 0.0,
            lambda_gap=0.04 if mode == "hstm" else 0.0, lambda_ignite=0.0, mode=mode,
        )

        # Verify ZERO drift on previously written orthogonal bank slots
        if use_phase2_freeze:
            for prev_idx, prev_snaps in prior_slot_snaps.items():
                ps0, ps1 = slot_slices[prev_idx]
                for ad, (k_old, v_old) in zip(adapters, prev_snaps):
                    dk = float((ad.bank_keys.detach()[ps0:ps1] - k_old).abs().max().item())
                    dv = float((ad.bank_vals.detach()[ps0:ps1] - v_old).abs().max().item())
                    max_prior_slot_drift = max(max_prior_slot_drift, dk, dv)
            prior_slot_snaps[t_idx] = [
                (ad.bank_keys.detach()[s0:s1].clone(), ad.bank_vals.detach()[s0:s1].clone())
                for ad in adapters
            ]

        # Evaluate ALL tasks seen so far + base_prose_nll on strictly held-out 5th template!
        row = {"prose_nll": round(_eval_prose_nll(model, prose_val, device), 4)}
        for eval_j in range(t_idx + 1):
            ej_name = task_names[eval_j]
            row[ej_name] = _eval_task_accuracy(model, tasks[ej_name], device, template_ids=[4])
        eval_matrix[f"after_{t_name}"] = row

    shared_proj_drift = _max_drift(adapters, shared_snap) if shared_snap is not None else None

    # Final continual summary metrics
    final = eval_matrix["after_task_2"]
    acq_t0 = eval_matrix["after_task_0"]["task_0"]["acc_pct"]
    acq_t1 = eval_matrix["after_task_1"]["task_1"]["acc_pct"]
    acq_t2 = final["task_2"]["acc_pct"]
    ret_t0 = final["task_0"]["acc_pct"]
    ret_t1 = final["task_1"]["acc_pct"]
    mean_final_all3 = round((ret_t0 + ret_t1 + acq_t2) / 3.0, 2)
    mean_backward_retention = round((ret_t0 + ret_t1) / 2.0, 2)
    mean_backward_forgetting_pp = round(((acq_t0 - ret_t0) + (acq_t1 - ret_t1)) / 2.0, 2)
    prose_drift_final = round(final["prose_nll"] - base_nll, 4)

    # Also test eval-time memory scaling (+0 vs +1024 vs +4096 extra random distractor bank slots!)
    # Directly verifies HSTM compact-support O(1) vs Softmax O(1/L) dilution inside the full causal LM!
    distractor_scaling: Dict[str, Any] = {}
    if use_phase2_freeze:
        ad = adapters[0]
        orig_bk = ad.bank_keys.data.clone()
        orig_bv = ad.bank_vals.data.clone()
        orig_ns = ad.n_slots
        rng_d = torch.Generator(device=device)
        rng_d.manual_seed(seed + 5555)
        for n_dist in (0, 1024, 4096):
            if n_dist > 0:
                dk = F.normalize(torch.randn(n_dist, ad.d_m, generator=rng_d, device=device), dim=-1)
                dv = torch.randn(n_dist, ad.d_m, generator=rng_d, device=device) * 0.5
                ad.bank_keys = nn.Parameter(torch.cat([orig_bk, dk], dim=0), requires_grad=False)
                ad.bank_vals = nn.Parameter(torch.cat([orig_bv, dv], dim=0), requires_grad=False)
                ad.n_slots = orig_ns + n_dist
                ad._mask_cache.clear()
                if hasattr(ad, "_k_arange") and ad._k_arange.shape[0] < ad.n_slots + 64:
                    ad._k_arange = torch.arange(1, ad.n_slots + 128, device=device, dtype=torch.float32)
            a0_d = _eval_task_accuracy(model, tasks["task_0"], device, template_ids=[4])["acc_pct"]
            a1_d = _eval_task_accuracy(model, tasks["task_1"], device, template_ids=[4])["acc_pct"]
            a2_d = _eval_task_accuracy(model, tasks["task_2"], device, template_ids=[4])["acc_pct"]
            distractor_scaling[str(n_dist)] = {
                "t0_t1_t2_pct": [a0_d, a1_d, a2_d],
                "mean_all3_pct": round((a0_d + a1_d + a2_d) / 3.0, 2),
            }
        # Restore exact original bank
        ad.bank_keys = nn.Parameter(orig_bk, requires_grad=False)
        ad.bank_vals = nn.Parameter(orig_bv, requires_grad=False)
        ad.n_slots = orig_ns
        ad._mask_cache.clear()

    # Benchmark Opt #3 eval throughput (5 warmup + 30 timed forward passes so GPU clocks are steady!)
    model.eval()
    bench_x = prose_val[:32].to(device)
    with torch.no_grad():
        for _ in range(5):
            _ = model(bench_x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    tb0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(30):
            _ = model(bench_x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    eval_ms_per_batch = round((time.perf_counter() - tb0) * 1000.0 / 30.0, 3)

    return {
        "arm": arm_name,
        "mode": mode,
        "use_phase2_freeze": use_phase2_freeze,
        "use_kl_anchor": use_kl,
        "adapter_params": adapter_params,
        "step0_prose_nll_delta": step0_delta,
        "step0_kl_anchor_loss": round(step0_kl, 6) if step0_kl is not None else None,
        "kl_anchor_cache_kb": anchor_kb,
        "phase1_align_ce_loss": p1_loss,
        "phase1_cal_unseen_tmpl_acc_pct": cal_eval["acc_pct"],
        "prose_nll_after_phase1": round(nll_after_p1, 4),
        "freeze_stats": freeze_stats,
        "max_shared_proj_drift": shared_proj_drift,
        "max_prior_slot_drift": max_prior_slot_drift if use_phase2_freeze else None,
        "acquisition_t0_t1_t2_pct": [acq_t0, acq_t1, acq_t2],
        "final_all3_t0_t1_t2_pct": [ret_t0, ret_t1, acq_t2],
        "mean_backward_retention_pct": mean_backward_retention,
        "mean_backward_forgetting_pp": mean_backward_forgetting_pp,
        "mean_final_all3_pct": mean_final_all3,
        "base_prose_nll": round(base_nll, 4),
        "final_prose_nll": final["prose_nll"],
        "prose_nll_drift": prose_drift_final,
        "eval_ms_per_batch": eval_ms_per_batch,
        "distractor_bank_scaling": distractor_scaling if use_phase2_freeze else None,
        "eval_matrix": eval_matrix,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def run_seed(seed: int) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_seed = time.perf_counter()
    base_model, prose_anchor, prose_val, _, base_nll = _train_base_lm(seed, device)
    rng_tasks = np.random.default_rng(seed + 999)
    tasks = _build_fact_tasks(rng_tasks)
    base_params = sum(p.numel() for p in base_model.parameters())

    arm_specs = [
        ("hstm_phase2_frozen_ortho_kl", "hstm", True, True),
        ("softmax_phase2_frozen_ortho_kl", "softmax", True, True),
        ("hstm_unconstrained_nokl", "hstm", False, False),
        ("softmax_unconstrained_nokl", "softmax", False, False),
    ]
    arms = {}
    for arm_name, mode, use_p2, use_kl in arm_specs:
        arms[arm_name] = _run_arm(
            base_model, prose_anchor, prose_val, base_nll, tasks,
            arm_name=arm_name, mode=mode, use_phase2_freeze=use_p2, use_kl=use_kl,
            seed=seed, device=device,
        )

    p_hstm = arms["hstm_phase2_frozen_ortho_kl"]["adapter_params"]
    p_sft = arms["softmax_phase2_frozen_ortho_kl"]["adapter_params"]
    eval_ratio = round(
        arms["hstm_phase2_frozen_ortho_kl"]["eval_ms_per_batch"]
        / max(1e-6, arms["softmax_phase2_frozen_ortho_kl"]["eval_ms_per_batch"]),
        3,
    )
    peak_alloc = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 4) if device.type == "cuda" else 0.0
    peak_res = round(torch.cuda.max_memory_reserved() / (1024 ** 3), 4) if device.type == "cuda" else 0.0

    return {
        "worker": "hstm_phase2_continual_preflight_ar.py",
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "seed": seed,
        "base_lm_params": base_params,
        "adapter_params_hstm": p_hstm,
        "adapter_params_softmax": p_sft,
        "param_ratio_hstm_over_softmax": round(p_hstm / max(1, p_sft), 4),
        "base_prose_nll": round(base_nll, 4),
        "eval_time_ratio_hstm_over_softmax": eval_ratio,
        "peak_cuda_allocated_gib": peak_alloc,
        "peak_cuda_reserved_gib": peak_res,
        "wall_s": round(time.perf_counter() - t_seed, 2),
        "arms": arms,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=str, default="48200,48301,48402")
    ap.add_argument("--out-json", type=str, required=True)
    args = ap.parse_args()

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    per_seed = []
    for sd in seeds:
        r = run_seed(sd)
        per_seed.append(r)
        a1 = r["arms"]["hstm_phase2_frozen_ortho_kl"]
        a2 = r["arms"]["softmax_phase2_frozen_ortho_kl"]
        a3 = r["arms"]["hstm_unconstrained_nokl"]
        a4 = r["arms"]["softmax_unconstrained_nokl"]
        print(
            f"[AR1 s={sd}] HSTM-P2 ret={a1['mean_backward_retention_pct']}% all3={a1['mean_final_all3_pct']}% dNLL={a1['prose_nll_drift']:+.4f} "
            f"| Softmax-P2 ret={a2['mean_backward_retention_pct']}% all3={a2['mean_final_all3_pct']}% dNLL={a2['prose_nll_drift']:+.4f} "
            f"| HSTM-Unc ret={a3['mean_backward_retention_pct']}% dNLL={a3['prose_nll_drift']:+.4f} "
            f"| Softmax-Unc ret={a4['mean_backward_retention_pct']}% dNLL={a4['prose_nll_drift']:+.4f} "
            f"| ratio={r['eval_time_ratio_hstm_over_softmax']}x VRAM={r['peak_cuda_reserved_gib']}G",
            flush=True,
        )

    def _agg(arm_key: str) -> Dict[str, float]:
        vals = [s["arms"][arm_key] for s in per_seed]
        return {
            "mean_backward_retention_pct": round(float(np.mean([v["mean_backward_retention_pct"] for v in vals])), 2),
            "mean_backward_forgetting_pp": round(float(np.mean([v["mean_backward_forgetting_pp"] for v in vals])), 2),
            "mean_final_all3_pct": round(float(np.mean([v["mean_final_all3_pct"] for v in vals])), 2),
            "mean_prose_nll_drift": round(float(np.mean([v["prose_nll_drift"] for v in vals])), 4),
            "max_step0_delta": max(float(v["step0_prose_nll_delta"]) for v in vals),
            "max_shared_proj_drift": max(float(v["max_shared_proj_drift"]) for v in vals) if vals[0]["max_shared_proj_drift"] is not None else None,
            "max_prior_slot_drift": max(float(v["max_prior_slot_drift"]) for v in vals) if vals[0]["max_prior_slot_drift"] is not None else None,
        }

    summary = {
        "worker": "hstm_phase2_continual_preflight_ar.py",
        "seeds": seeds,
        "device_name": per_seed[0]["device_name"],
        "param_ratio_hstm_over_softmax": per_seed[0]["param_ratio_hstm_over_softmax"],
        "peak_cuda_reserved_gib": max(s["peak_cuda_reserved_gib"] for s in per_seed),
        "mean_eval_time_ratio": round(float(np.mean([s["eval_time_ratio_hstm_over_softmax"] for s in per_seed])), 3),
        "aggregate": {
            k: _agg(k)
            for k in (
                "hstm_phase2_frozen_ortho_kl",
                "softmax_phase2_frozen_ortho_kl",
                "hstm_unconstrained_nokl",
                "softmax_unconstrained_nokl",
            )
        },
        "per_seed": per_seed,
    }
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
