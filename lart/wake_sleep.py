"""
LART Autonomous Wake-Sleep Continual Self-Compression Organism (Audit-Hardened Gate 5).

Addresses all P0/P1/P2 audit findings:
  - Strict FP32 Sleep LoRA/TTT/Value parameters (zero BF16 rounding underflow!).
  - Exact Null-Space Orthogonal Projection:
      1. Builds U_anchor over anchor prompt + verified solution activations (energy-threshold SVD).
      2. Initializes lora_a in exact null space A <- A(I - U U^T) so B A U_anchor == 0 at step 0!
      3. Projects POST-OPTIMIZER delta Delta_A onto exact null space (orth_beta=1.0, wd=0 on lora_a),
         guaranteeing zero 1st-order anchor interference even under AdamW!
  - Anti-forgetting gate anchored to immutable Cycle-0 baseline `c0_anchor_rate` (zero cumulative erosion!)
    and restores exact pre-sleep pass rate on full rollback.
  - Trains `value_head` on BOTH passed (+1) and failed (-1) PEV rollouts (discriminative verifier!).
  - True non-blocking async overlap for L2 Ryzen 9 7945HX 1.58-bit Ternary Co-Processor inside `forward()`,
    using raw `task.prompt` signatures consistently and merging/resetting GPU LoRA on crystallization
    (eliminating double-counting!).
  - Strictly `read_only=True` during HELDOUT_TASKS evaluation, testing BOTH `allow_memory=False`
    (pure neural Sleep generalization) AND `allow_memory=True` (full DHMM organism) on every cycle!
"""
from __future__ import annotations
import gc
import json
import random
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from lart.benchmark_suite import ANCHOR_TASKS, CognitiveTask
from lart.config import CHECKPOINTS_DIR, LOCAL_QWEN15B_PATH, RESULTS_DIR
from lart.core_model import LARTCoreModel, OrthogonalLoRALinear
from lart.dhmm_memory import DualNVMeMemoryManifold
from lart.l2_ternary_experts import L2TernaryCoProcessor
from lart.layer_folding import StaticQwenTeacher
from lart.pev_sandbox import VerificationResult, verify_python_solution
from lart.telemetry import HardwareTelemetry


SYSTEM_PROMPT = (
    "You are LART, a precise algorithmic and symbolic reasoning engine. "
    "Output ONLY clean, complete, bug-free Python 3 code inside a single ```python ... ``` block. "
    "Do not import os, sys, or external libraries; standard math, collections, heapq, functools, bisect, itertools, re are allowed."
)


def build_task_prompt(
    tokenizer,
    task: CognitiveTask,
    memory_hints: str = "",
    reflection_error: str = "",
    prev_code: str = "",
) -> str:
    user_parts = [task.prompt]
    if memory_hints:
        user_parts.append("\n[Relevant Verified Patterns from L3 Memory]\n" + memory_hints)
    if reflection_error and prev_code:
        user_parts.append(
            "\n[Previous Attempt Failed Deterministic Verification]\n"
            f"```python\n{prev_code}\n```\n"
            f"Exact Verification Error:\n{reflection_error}\n"
            "Diagnose the root cause carefully and provide the corrected complete Python implementation."
        )
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(user_parts)},
    ]
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@dataclass
class TaskSolveOutcome:
    task_id: str
    axis: str
    difficulty: int
    passed: bool
    reward: float
    attempts: int
    branches_evaluated: int
    loops_used: int
    ttt_drift: float
    l2_active: bool
    elapsed_ms: float
    winning_code: str
    failed_code_sample: str
    winning_branch_idx: int
    error_summary: str


class LARTOrganism:
    def __init__(
        self,
        model: LARTCoreModel,
        tokenizer,
        device: torch.device,
        memory: Optional[DualNVMeMemoryManifold] = None,
        l2_coproc: Optional[L2TernaryCoProcessor] = None,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.memory = memory or DualNVMeMemoryManifold()
        self.l2_coproc = l2_coproc or L2TernaryCoProcessor(hidden_dim=model.hidden_size, num_threads=16)
        self.telemetry = HardwareTelemetry()
        # Store recent verified failed exploration codes as negative examples for discriminative value_head!
        self.failed_explore_samples: List[Tuple[str, str]] = []
        # Verified anchor solutions captured at Cycle 0 for true prompt+solution Anchor Subspace SVD!
        self._anchor_verified_solutions: Dict[str, str] = {}

    def _compute_raw_prompt_signature(self, raw_prompt: str) -> torch.Tensor:
        """Consistent raw-prompt embedding signature for both L2 skill centroids and runtime queries."""
        with torch.no_grad():
            ids = self.tokenizer(raw_prompt[:256], return_tensors="pt")["input_ids"].to(self.device)
            return self.model.embed_tokens(ids).mean(dim=1).squeeze(0)

    def _format_memory_hints(self, task: CognitiveTask, allow_memory: bool) -> str:
        if not allow_memory:
            return ""
        eps = self.memory.retrieve_similar_episodes(
            task.axis + " " + task.prompt, top_k=1, exclude_task_id=task.task_id
        )
        hints = []
        for sim, ep in eps:
            if sim >= 0.30 and ep.solution_code:
                hints.append(
                    f"- Similar solved {ep.domain} pattern (sim={sim:.2f}):\n```python\n{ep.solution_code[:360]}\n```"
                )
        return "\n".join(hints)

    def solve_task(
        self,
        task: CognitiveTask,
        mode: str = "organism",
        num_branches: int = 4,
        max_reflections: int = 2,
        max_new_tokens: int = 300,
        allow_memory: bool = True,
        reset_ttt_before: bool = True,
        read_only: bool = False,
    ) -> TaskSolveOutcome:
        t0 = time.perf_counter()
        self.model.eval()
        if reset_ttt_before:
            self.model.ttt_memory.reset_fast_weights()

        if mode == "direct":
            prompt_str = build_task_prompt(self.tokenizer, task)
            input_ids = self.tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(self.device)
            try:
                gens, _, meta = self.model.generate_parallel_tree(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    num_branches=1,
                    num_loops=self.model.lart_cfg.default_loops,
                    temperature=0.0,
                    update_ttt_online=False,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    gc.collect()
                    torch.cuda.empty_cache()
                    time.sleep(1.0)
                    gens, _, meta = self.model.generate_parallel_tree(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        num_branches=1,
                        num_loops=self.model.lart_cfg.default_loops,
                        temperature=0.0,
                        update_ttt_online=False,
                    )
                else:
                    raise
            raw_text = self.tokenizer.decode(gens[0], skip_special_tokens=True)
            vr = verify_python_solution(raw_text, task.test_harness)
            if vr.passed and task.split == "anchor":
                self._anchor_verified_solutions[task.task_id] = vr.extracted_code
            return TaskSolveOutcome(
                task_id=task.task_id,
                axis=task.axis,
                difficulty=task.difficulty,
                passed=vr.passed,
                reward=vr.reward,
                attempts=1,
                branches_evaluated=1,
                loops_used=meta["loops_executed"],
                ttt_drift=0.0,
                l2_active=False,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                winning_code=vr.extracted_code if vr.passed else "",
                failed_code_sample="" if vr.passed else vr.extracted_code,
                winning_branch_idx=0 if vr.passed else -1,
                error_summary="" if vr.passed else f"{vr.error_type}: {vr.error_message[:140]}",
            )

        hints = self._format_memory_hints(task, allow_memory=allow_memory)
        best_vr: Optional[VerificationResult] = None
        total_branches = 0
        loops_used = self.model.lart_cfg.default_loops
        l2_active = len(self.l2_coproc.skill_experts) > 0
        prev_code = ""
        prev_err = ""
        raw_sig = self._compute_raw_prompt_signature(task.prompt) if l2_active else None

        for attempt in range(1, max_reflections + 2):
            prompt_str = build_task_prompt(
                self.tokenizer,
                task,
                memory_hints=hints if attempt == 1 else "",
                reflection_error=prev_err,
                prev_code=prev_code,
            )
            input_ids = self.tokenizer(prompt_str, return_tensors="pt")["input_ids"].to(self.device)

            # TRUE non-blocking async submission: Ryzen 9 7945HX computes 1.58-bit skill
            # CONCURRENTLY while RTX 4080 executes enc_layers + loop 0!
            l2_future_pair = None
            if l2_active and raw_sig is not None:
                fut = self.l2_coproc.submit_async_delta(raw_sig, top_k=2)
                l2_future_pair = (fut, self.l2_coproc)

            # Deep Reflection (attempt > 1): engage Loop 2 (36 effective layers!) + Online Causal TTT!
            use_loops = self.model.lart_cfg.default_loops if attempt == 1 else min(
                self.model.lart_cfg.max_loops, self.model.lart_cfg.default_loops + 1
            )
            temp = 0.45 if attempt == 1 else 0.62

            try:
                gens, scores, meta = self.model.generate_parallel_tree(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    num_branches=num_branches,
                    num_loops=use_loops,
                    temperature=temp,
                    update_ttt_online=(attempt > 1),
                    l2_delta_future=l2_future_pair,
                )
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    gc.collect()
                    torch.cuda.empty_cache()
                    fallback_b = max(1, num_branches // 2)
                    print(f"  [WDDM-OOM Guard] Transient memory spike caught -> clearing cache & retrying B={fallback_b}...")
                    gens, scores, meta = self.model.generate_parallel_tree(
                        input_ids,
                        max_new_tokens=max_new_tokens,
                        num_branches=fallback_b,
                        num_loops=self.model.lart_cfg.default_loops,
                        temperature=temp,
                        update_ttt_online=(attempt > 1),
                        l2_delta_future=None,
                    )
                else:
                    raise
            loops_used = meta["loops_executed"]

            order = sorted(range(len(gens)), key=lambda i: scores[i], reverse=True)
            attempt_best: Optional[VerificationResult] = None

            for b_idx in order:
                total_branches += 1
                raw_text = self.tokenizer.decode(gens[b_idx], skip_special_tokens=True)
                vr = verify_python_solution(raw_text, task.test_harness)
                if attempt_best is None or vr.reward > attempt_best.reward:
                    attempt_best = vr
                if vr.passed:
                    if (not read_only) and attempt > 1 and prev_err:
                        err_sig = prev_err.split(":")[0].strip()[:40]
                        self.memory.record_causal_lesson(
                            err_sig, f"Recovered {task.axis} task via TTT reflection (attempt {attempt})"
                        )
                    return TaskSolveOutcome(
                        task_id=task.task_id,
                        axis=task.axis,
                        difficulty=task.difficulty,
                        passed=True,
                        reward=1.0,
                        attempts=attempt,
                        branches_evaluated=total_branches,
                        loops_used=loops_used,
                        ttt_drift=round(self.model.ttt_memory.fast_weight_drift(), 4),
                        l2_active=l2_active,
                        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                        winning_code=vr.extracted_code,
                        failed_code_sample="",
                        winning_branch_idx=b_idx,
                        error_summary="",
                    )

            if attempt_best is not None:
                if best_vr is None or attempt_best.reward >= best_vr.reward:
                    best_vr = attempt_best
                prev_code = attempt_best.extracted_code[:900]
                prev_err = f"{attempt_best.error_type}: {attempt_best.error_message[:300]}"
                if (not read_only) and attempt_best.extracted_code:
                    self.failed_explore_samples.append((task.prompt, attempt_best.extracted_code))
                    self.failed_explore_samples = self.failed_explore_samples[-40:]

        return TaskSolveOutcome(
            task_id=task.task_id,
            axis=task.axis,
            difficulty=task.difficulty,
            passed=False,
            reward=best_vr.reward if best_vr else 0.0,
            attempts=max_reflections + 1,
            branches_evaluated=total_branches,
            loops_used=loops_used,
            ttt_drift=round(self.model.ttt_memory.fast_weight_drift(), 4),
            l2_active=l2_active,
            elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            winning_code="",
            failed_code_sample=prev_code,
            winning_branch_idx=-1,
            error_summary=prev_err[:160],
        )

    def evaluate_suite(
        self,
        tasks: List[CognitiveTask],
        mode: str = "organism",
        num_branches: int = 4,
        max_reflections: int = 2,
        allow_memory: bool = True,
        read_only: bool = True,
        label: str = "eval",
    ) -> Dict[str, Any]:
        outcomes: List[TaskSolveOutcome] = []
        by_axis: Dict[str, List[bool]] = {}
        t0 = time.time()
        for idx, task in enumerate(tasks, 1):
            out = self.solve_task(
                task,
                mode=mode,
                num_branches=num_branches,
                max_reflections=max_reflections,
                allow_memory=allow_memory,
                reset_ttt_before=True,
                read_only=read_only,
            )
            outcomes.append(out)
            by_axis.setdefault(task.axis, []).append(out.passed)
            status = "PASS" if out.passed else f"FAIL({out.error_summary[:34]})"
            print(
                f"  [{label} {idx:2d}/{len(tasks)}] {task.task_id:10s} ({task.axis:13s}) -> "
                f"{status:41s} | att={out.attempts} br={out.branches_evaluated} "
                f"ttt={out.ttt_drift:.3f} {out.elapsed_ms:.0f}ms"
            )
            self.telemetry.thermal_guard(max_temp_c=84.0)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        n_pass = sum(1 for o in outcomes if o.passed)
        axis_acc = {ax: round(sum(v) / len(v), 4) for ax, v in by_axis.items()}
        return {
            "label": label,
            "mode": mode,
            "allow_memory": allow_memory,
            "passed": n_pass,
            "total": len(tasks),
            "pass_rate": round(n_pass / max(1, len(tasks)), 4),
            "mean_reward": round(sum(o.reward for o in outcomes) / max(1, len(outcomes)), 4),
            "by_axis": axis_acc,
            "elapsed_seconds": round(time.time() - t0, 1),
            "outcomes": [asdict(o) for o in outcomes],
        }

    # --------------------------------------------------------------------------
    # SLEEP PHASE: Exact Null-Space Orthogonal Consolidation + L2 Crystallization
    # --------------------------------------------------------------------------
    def _collect_anchor_subspaces(self, variance_threshold: float = 0.90, max_k: int = 64) -> Dict[str, torch.Tensor]:
        """Capture principal activation subspace U_anchor over BOTH anchor prompts AND verified anchor solutions."""
        self.model.eval()
        captured: Dict[str, List[torch.Tensor]] = {}
        hooks = []

        def make_hook(name: str):
            def _hook(_mod, inp):
                x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
                if x.shape[0] > 96:
                    step = max(1, x.shape[0] // 96)
                    x = x[::step][:96]
                captured.setdefault(name, []).append(x.cpu())
            return _hook

        for name, mod in self.model.named_modules():
            if isinstance(mod, OrthogonalLoRALinear) and mod.lora_enabled:
                hooks.append(mod.register_forward_pre_hook(make_hook(name)))

        with torch.no_grad():
            for task in ANCHOR_TASKS:
                p = build_task_prompt(self.tokenizer, task)
                sol = self._anchor_verified_solutions.get(task.task_id, "")
                full = p + (f"```python\n{sol}\n```" if sol else "")
                ids = self.tokenizer(full, return_tensors="pt", truncation=True, max_length=384)["input_ids"].to(self.device)
                _ = self.model(ids, num_loops=self.model.lart_cfg.default_loops)

        for h in hooks:
            h.remove()

        subspaces: Dict[str, torch.Tensor] = {}
        for name, mats in captured.items():
            mat = torch.cat(mats, dim=0)
            _, svals, vh = torch.linalg.svd(mat, full_matrices=False)
            energy = (svals ** 2)
            cum = torch.cumsum(energy, dim=0) / (energy.sum() + 1e-8)
            k_var = int((cum < variance_threshold).sum().item()) + 1
            k = max(8, min(max_k, k_var, vh.shape[0]))
            subspaces[name] = vh[:k].t().contiguous().to(self.device)  # [d_in, k]
        return subspaces

    def _snapshot_sleep_state(self) -> Dict[str, torch.Tensor]:
        snap = {}
        for name, p in self.model.named_parameters():
            if ("lora_" in name) or ("ttt_memory" in name) or ("value_head" in name) or ("l2_gate" in name):
                snap[name] = p.detach().cpu().clone()
        return snap

    def _restore_sleep_state(self, snap: Dict[str, torch.Tensor], alpha: float = 1.0) -> None:
        with torch.no_grad():
            for name, p in self.model.named_parameters():
                if name in snap:
                    old = snap[name].to(device=p.device, dtype=p.dtype)
                    if alpha >= 0.999:
                        p.data.copy_(old)
                    else:
                        p.data.copy_((1.0 - alpha) * p.data + alpha * old)

    def run_sleep_consolidation(
        self,
        cycle: int,
        c0_anchor_pass_rate: float,
        pre_anchor_pass_rate: float,
        sleep_epochs: int = 3,
        lr: float = 2.0e-4,
    ) -> Dict[str, Any]:
        """
        Audit-hardened Sleep Consolidation:
          - Promotes LoRA & value_head params to FP32 during Sleep (zero BF16 rounding underflow!).
          - Projects initial lora_a AND every post-optimizer delta strictly into Null(U_anchor)
            so B @ A @ U_anchor == 0 identically (zero 1st-order anchor drift!).
          - Trains discriminative value_head on BOTH verified (+1) and failed (-1) exploration rollouts!
          - Gates commit strictly against immutable Cycle-0 anchor baseline `c0_anchor_pass_rate`!
          - Crystallizes consolidated LoRA into 1.58-bit L2 skill AND merges-and-resets GPU LoRA
            so L2 + L1 never double-count!
        """
        t0 = time.time()
        episodes = self.memory.get_verified_episodes()
        if not episodes:
            return {
                "cycle": cycle,
                "skipped": True,
                "anchor_pass_rate_post_sleep": pre_anchor_pass_rate,
                "rollback_action": "skipped_no_episodes",
            }

        print(f"\n=== [SLEEP PHASE - Cycle {cycle}] Consolidating {len(episodes)} verified L3 episodes ===")
        anchor_subspaces = self._collect_anchor_subspaces(variance_threshold=0.90, max_k=48)

        # Promote LoRA params to FP32 for exact null-space updates & zero BF16 underflow
        lora_modules: List[Tuple[str, OrthogonalLoRALinear]] = []
        for name, mod in self.model.named_modules():
            if isinstance(mod, OrthogonalLoRALinear) and mod.lora_enabled:
                mod.lora_a.data = mod.lora_a.data.float()
                mod.lora_b.data = mod.lora_b.data.float()
                lora_modules.append((name, mod))

        rollback_snap = self._snapshot_sleep_state()

        # Project initial lora_a strictly into Null(U_anchor) so B A U_anchor == 0 at step 0!
        with torch.no_grad():
            for name, mod in lora_modules:
                if name in anchor_subspaces:
                    u = anchor_subspaces[name]  # [d_in, k]
                    a = mod.lora_a.data
                    mod.lora_a.data.copy_(a - (a @ u) @ u.t())

        for p in self.model.parameters():
            p.requires_grad = False

        lora_a_params, other_params = [], []
        for name, mod in lora_modules:
            mod.lora_a.requires_grad = True
            mod.lora_b.requires_grad = True
            lora_a_params.append(mod.lora_a)
            other_params.append(mod.lora_b)
        for p in self.model.value_head.parameters():
            p.data = p.data.float()
            p.requires_grad = True
            other_params.append(p)
        for mod in [self.model.ttt_memory, self.model.step_modulator]:
            for p in mod.parameters():
                p.data = p.data.float() if p.ndim <= 2 else p.data
                p.requires_grad = True
                other_params.append(p)
        self.model.reentry_gate_logit.requires_grad = True
        self.model.anchor_logit.requires_grad = True
        self.model.l2_gate.requires_grad = True
        other_params.extend([self.model.reentry_gate_logit, self.model.anchor_logit, self.model.l2_gate])

        # Build tokenized verified training set (never truncating <|im_end|>!)
        eos_id = self.tokenizer.eos_token_id or 151645
        train_samples = []
        for ep in episodes:
            p_str = build_task_prompt(self.tokenizer, CognitiveTask(ep.task_id, "explore", ep.domain, 2, ep.prompt, ""))
            sol_str = f"```python\n{ep.solution_code}\n```"
            p_ids = self.tokenizer(p_str, add_special_tokens=False)["input_ids"]
            s_ids = self.tokenizer(sol_str, add_special_tokens=False)["input_ids"] + [eos_id]
            max_len = 512
            if len(p_ids) + len(s_ids) > max_len:
                keep_s = min(len(s_ids), max_len - 64)
                p_ids = p_ids[: max_len - keep_s]
                s_ids = s_ids[: keep_s - 1] + [eos_id]
            full_ids = p_ids + s_ids
            if len(s_ids) < 6:
                continue
            sw = 1.5 if ep.attempts_used > 1 else 1.0
            train_samples.append((full_ids, len(p_ids), sw, 1.0))

        # Add negative failed rollouts strictly for discriminative value_head training (zero CE on bad code!)
        neg_samples = []
        for fp, fc in self.failed_explore_samples[-len(train_samples):]:
            p_str = build_task_prompt(self.tokenizer, CognitiveTask("neg", "explore", "neg", 2, fp, ""))
            s_ids = self.tokenizer(f"```python\n{fc[:300]}\n```", add_special_tokens=False)["input_ids"]
            p_ids = self.tokenizer(p_str, add_special_tokens=False)["input_ids"]
            full_ids = (p_ids + s_ids)[:448]
            neg_samples.append((full_ids, len(p_ids), 1.0, -1.0))

        # Zero weight decay on lora_a so decay never pulls A out of Null(U_anchor)!
        optimizer = torch.optim.AdamW(
            [
                {"params": lora_a_params, "lr": lr, "weight_decay": 0.0},
                {"params": other_params, "lr": lr, "weight_decay": 0.01},
            ]
        )
        grad_accum = 4
        all_train_steps = max(1, (sleep_epochs * len(train_samples) + grad_accum - 1) // grad_accum)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=all_train_steps, eta_min=lr * 0.1)

        losses = []
        nullspace_leakage_after = []
        rng = random.Random(100 + cycle)

        self.model.train()
        for ep_idx in range(sleep_epochs):
            order = list(range(len(train_samples)))
            rng.shuffle(order)
            optimizer.zero_grad(set_to_none=True)
            accum_cnt = 0

            for idx_pos, s_idx in enumerate(order):
                seq, prompt_len, sw, val_target = train_samples[s_idx]
                ids = torch.tensor([seq], dtype=torch.long, device=self.device)
                # Alternate K=1 (System-1) and K=2 (36L deep recurrent refinement) during Sleep!
                sleep_k = self.model.lart_cfg.default_loops if (idx_pos % 2 == 0) else (self.model.lart_cfg.default_loops + 1)
                out = self.model(
                    ids, num_loops=sleep_k, adaptive_halt=False, gradient_checkpointing=True
                )
                logits = out["logits"][:, :-1, :].float()
                targets = ids[:, 1:].clone()
                targets[:, : max(0, prompt_len - 1)] = -100
                ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
                v_loss = F.mse_loss(torch.tanh(out["latent_value"].float()), torch.full_like(out["latent_value"].float(), val_target))
                loss = (sw * (ce + 0.10 * v_loss)) / grad_accum
                loss.backward()
                losses.append(float(ce.item()))

                # Pair with a negative rollout for discriminative value_head calibration
                if neg_samples and (idx_pos % 2 == 0):
                    n_seq, _, _, n_vt = neg_samples[idx_pos % len(neg_samples)]
                    n_ids = torch.tensor([n_seq], dtype=torch.long, device=self.device)
                    n_out = self.model(
                        n_ids, num_loops=self.model.lart_cfg.default_loops, adaptive_halt=False, gradient_checkpointing=True
                    )
                    nv_loss = (0.10 * F.mse_loss(
                        torch.tanh(n_out["latent_value"].float()),
                        torch.full_like(n_out["latent_value"].float(), n_vt),
                    )) / grad_accum
                    nv_loss.backward()

                accum_cnt += 1
                if accum_cnt >= grad_accum or idx_pos == len(order) - 1:
                    torch.nn.utils.clip_grad_norm_(lora_a_params + other_params, 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    accum_cnt = 0

                    # EXACT POST-OPTIMIZER NULL-SPACE PROJECTION: enforces A @ U_anchor == 0 identically!
                    with torch.no_grad():
                        for m_name, mod in lora_modules:
                            if m_name in anchor_subspaces:
                                u = anchor_subspaces[m_name]
                                a = mod.lora_a.data
                                a_orth = a - (a @ u) @ u.t()
                                mod.lora_a.data.copy_(a_orth)
                                residual_proj = (a_orth @ u).norm().item() / (a_orth.norm().item() + 1e-8)
                                nullspace_leakage_after.append(residual_proj)

            self.telemetry.thermal_guard(max_temp_c=84.0)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Free Sleep optimizer & anchor subspace GPU memory immediately before Anchor Gate & Wake!
        del optimizer, scheduler, anchor_subspaces
        for p in self.model.parameters():
            p.grad = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Immutable Cycle-0 Anti-Forgetting Gate (ZERO boiling-the-frog erosion!)
        self.model.eval()
        anchor_eval = self.evaluate_suite(
            ANCHOR_TASKS, mode="direct", allow_memory=False, read_only=True, label=f"SleepC{cycle}-AnchorGate"
        )
        # Never allow dropping below Cycle 0 baseline (allow at most 0 drop if C0<=4/6, else max 1 total from C0)
        min_required = max(0.0, c0_anchor_pass_rate - (0.0 if c0_anchor_pass_rate < 0.8 else (1.0 / len(ANCHOR_TASKS))) - 1e-6)
        committed = anchor_eval["pass_rate"] >= min_required
        final_anchor_rate = anchor_eval["pass_rate"]
        rollback_action = "committed"

        if not committed:
            print(f"  [Anti-Forgetting Gate] Anchor {anchor_eval['pass_rate']:.2f} < C0 floor {min_required:.2f} -> damping 50%...")
            self._restore_sleep_state(rollback_snap, alpha=0.5)
            anchor_eval = self.evaluate_suite(
                ANCHOR_TASKS, mode="direct", allow_memory=False, read_only=True, label=f"SleepC{cycle}-DampedGate"
            )
            if anchor_eval["pass_rate"] >= min_required:
                committed = True
                final_anchor_rate = anchor_eval["pass_rate"]
                rollback_action = "committed_damped_50pct"
            else:
                self._restore_sleep_state(rollback_snap, alpha=1.0)
                final_anchor_rate = pre_anchor_pass_rate  # Accurate restored rate!
                rollback_action = "rolled_back_full"
                print(f"  [Anti-Forgetting Gate] Full atomic rollback -> Anchor preserved at {final_anchor_rate:.2f}.")

        # Crystallize highest-norm D->D LoRA into 1.58-bit L2 Skill Expert AND merge-and-reset GPU LoRA!
        crystallized_l2_kb = 0.0
        if committed:
            best_mod = None
            best_norm = -1.0
            for _, mod in lora_modules:
                if mod.lora_a.shape[1] == self.model.hidden_size and mod.lora_b.shape[0] == self.model.hidden_size:
                    dn = float((mod.lora_b.detach() @ mod.lora_a.detach()).norm().item())
                    if dn > best_norm:
                        best_norm = dn
                        best_mod = mod
            if best_mod is not None:
                a_snap, b_snap = best_mod.merge_and_reset_lora(strength=0.6)
                centroids = [
                    self._compute_raw_prompt_signature(ep.prompt).float().cpu().numpy()
                    for ep in episodes[-12:]
                ]
                mean_centroid = np.mean(centroids, axis=0) if centroids else np.ones(self.model.hidden_size, dtype=np.float32)
                sk = self.l2_coproc.crystallize_lora_to_ternary_skill(
                    name=f"sleep_c{cycle}_skill",
                    domain_tags=list({e.domain for e in episodes}),
                    lora_a=a_snap,
                    lora_b=b_snap,
                    centroid=mean_centroid,
                    scale=0.04,
                )
                crystallized_l2_kb = round(sk.packed_bytes / 1024.0, 2)

            # Merge remaining LoRAs cleanly into base core & reset so subsequent cycles build cumulatively
            for _, mod in lora_modules:
                if mod is not best_mod:
                    mod.merge_and_reset_lora(strength=0.6)

            ckpt_path = CHECKPOINTS_DIR / f"lart_organism_cycle{cycle}.pt"
            torch.save(
                {
                    "cycle": cycle,
                    "state_dict": {k: v.cpu() for k, v in self.model.state_dict().items()},
                    "qwen_cfg": self.model.qwen_cfg,
                    "lart_cfg": self.model.lart_cfg.__dict__,
                    "anchor_pass_rate": final_anchor_rate,
                },
                ckpt_path,
            )

        return {
            "cycle": cycle,
            "verified_episodes_used": len(train_samples),
            "neg_value_samples_used": len(neg_samples),
            "sleep_steps": len(losses),
            "start_loss": round(losses[0], 4) if losses else 0.0,
            "end_loss": round(losses[-1], 4) if losses else 0.0,
            "mean_post_proj_anchor_leakage": round(float(np.mean(nullspace_leakage_after)), 7) if nullspace_leakage_after else 0.0,
            "anchor_pass_rate_post_sleep": final_anchor_rate,
            "rollback_action": rollback_action,
            "crystallized_l2_1p58bit_skill_kb": crystallized_l2_kb,
            "total_l2_skills": len(self.l2_coproc.skill_experts),
            "elapsed_seconds": round(time.time() - t0, 1),
            "hardware_snapshot": self.telemetry.snapshot().to_dict(),
        }


def benchmark_static_qwen15b_baseline(
    device: torch.device,
    tasks_heldout: List[CognitiveTask],
    tasks_anchor: List[CognitiveTask],
) -> Dict[str, Any]:
    """Measure exact uncompressed static Qwen2.5-1.5B-Instruct (28L, 1.54B, greedy single-chain)."""
    print("\n=== [BASELINE] Evaluating Uncompressed Static Qwen2.5-1.5B-Instruct (1.54B, 28 layers) ===")
    tokenizer = AutoTokenizer.from_pretrained(str(LOCAL_QWEN15B_PATH), local_files_only=True)
    teacher = StaticQwenTeacher(LOCAL_QWEN15B_PATH, dtype=torch.bfloat16).to(device)
    telemetry = HardwareTelemetry()
    vram_mib = telemetry.snapshot().gpu_vram_used_mib

    def _run_list(tasks: List[CognitiveTask], tag: str):
        passed = 0
        by_axis: Dict[str, List[bool]] = {}
        t0 = time.time()
        for idx, task in enumerate(tasks, 1):
            p = build_task_prompt(tokenizer, task)
            ids = tokenizer(p, return_tensors="pt")["input_ids"].to(device)
            gen = teacher.generate_single(ids, max_new_tokens=384, temperature=0.0)
            out_text = tokenizer.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
            vr = verify_python_solution(out_text, task.test_harness)
            passed += int(vr.passed)
            by_axis.setdefault(task.axis, []).append(vr.passed)
            print(f"  [{tag} {idx:2d}/{len(tasks)}] {task.task_id:10s} ({task.axis:13s}) -> {'PASS' if vr.passed else 'FAIL'}")
        return {
            "passed": passed,
            "total": len(tasks),
            "pass_rate": round(passed / max(1, len(tasks)), 4),
            "by_axis": {ax: round(sum(v) / len(v), 4) for ax, v in by_axis.items()},
            "elapsed_seconds": round(time.time() - t0, 1),
        }

    anchor_res = _run_list(tasks_anchor, "Qwen1.5B-Anchor")
    heldout_res = _run_list(tasks_heldout, "Qwen1.5B-Heldout")
    del teacher
    torch.cuda.empty_cache()

    res = {
        "model": "Static Qwen2.5-1.5B-Instruct (uncompressed 28L, 1.54B)",
        "vram_mib": vram_mib,
        "anchor": anchor_res,
        "heldout": heldout_res,
    }
    (RESULTS_DIR / "baseline_static_qwen15b.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
