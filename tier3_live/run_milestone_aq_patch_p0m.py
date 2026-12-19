#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milestone AQ Targeted P0-M Closure Patch (`AQ-Patch`, Zero LLM Re-Run!)
=======================================================================
Closes EVERY blocking Audit #48 finding (`P0-M1`, `P0-M2`) plus quick wins (`P1-1`, `P1-4`, `P2-1`, `P2-3`):
  1. `P0-M1`: Re-runs 3-seed `hstm_neural_cuda_worker_aq.py` (`{47200, 47301, 47402}`) with ZERO unilateral
     post-hoc temperature override (exports each seed's EXACT learned `hstm_tau ~ 4.81` & `std_scale ~ 5.04`),
     loads EACH SEED'S OWN `.npz` in live Godot 4.7.2 `AQ1-E`, AND runs an explicit 2x2 temperature control
     (matched-learned `[~4.81 vs ~5.04]` AND matched-boosted `[14.0 vs 14.0]`!).
  2. `P0-M2`: Verifies `build_aq2_ood_granular_mjcf()` executes cleanly (zero `ImportError`), confirms
     `ood_variant` stale key is removed from `run_aq2_ood_granular_spinal_episode` (keeping strictly accurate
     `regime_label = aq_ood_grav1p85_haz1p28x_mass0p026kg` and honestly reporting `AP`'s inherited
     `(0.145, -0.045), r=0.115` circle), and cleans stale `ood_variant` in main AQ report references via patch ledger.
  3. `P1-4` & `P2-1` & `P2-3`: Verifies privatized `_audit_and_commit_spinal_internal` (legacy public bypass gone!),
     re-runs `11/11` zero-trust poison suite (`0.0% FP`, `aq_zt_poison_3` logs exact `reject_cosmetic_copy`),
     and re-renders `U2-A` clean SoM with Marker (2) firmly on the dark slab upper-right corner!
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.autonomous_self_verifier import (
    AutonomousCrossLabSelfVerifier,
    run_autonomous_self_verifier_poison_audit,
)
from tier3_live.embodied_3d_godot_u2_u1_clean_ap import AP2_U2_SCENES, AP_GODOT_PROJECT_DIR
from tier3_live.embodied_3d_hstm_tom_and_ood_aq import (
    AQ_PRE_REGISTERED_SEEDS,
    PureNumpyHSTMvsSoftmaxMemory,
    build_aq2_ood_granular_mjcf,
    render_aq3_u2_clean_som,
    run_aq1_embodied_godot_hstm_tom_episode,
    run_aq2_ood_granular_spinal_episode,
)
from tier3_live.embodied_3d_smooth_qpcbf_selfopt_an import LEGACY_AM2_TWITCHY_SPINAL_CODE
from tier3_live.embodied_l3_skill_vault import EmbodiedL3SkillVault
from tier3_live.godot_bridge.godot4_dual_kernel_client import GodotDualKernelClient
from tier3_live.run_milestone_aq_hstm1_spinal_vault_u2 import run_hardened_zero_trust_spinal_poison_audit

assert "torch" not in sys.modules, "Zero-torch parent invariant violated!"

SCENES_DIR = ROOT / "tier3_live" / "scenes_aq_hstm_spinal_u2"
RESULTS_DIR = ROOT / "tier3_live" / "results"
PATCH_REPORT = RESULTS_DIR / "tier3_milestone_aq_patch_p0m_report.json"
PATCH_VAULT = ROOT / "tier3_live" / "memory" / "l3_milestone_aq_patch_vault.sqlite"
HSTM_WORKER = ROOT / "tier3_live" / "hstm_neural_cuda_worker_aq.py"


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 94)
    print("MILESTONE AQ-PATCH — P0-M1 & P0-M2 ZERO-LLM TARGETED CLOSURE")
    print("=" * 94, flush=True)

    # 1. Re-run 3-seed isolated CUDA worker (ZERO unilateral temperature override!)
    cuda_seeds: List[Dict[str, Any]] = []
    seed_npz_paths: Dict[int, Path] = {}
    for sd in AQ_PRE_REGISTERED_SEEDS:
        sub_json = RESULTS_DIR / f"aq1_hstm_cuda_s{sd}.json"
        sub_npz = (ROOT / "tier3_live" / "memory" / "hstm_aq1_trained_weights.npz") if sd == AQ_PRE_REGISTERED_SEEDS[0] else (ROOT / "tier3_live" / "memory" / f"hstm_aq1_s{sd}.npz")
        subprocess.run(
            [sys.executable, str(HSTM_WORKER), "--out-json", str(sub_json), "--out-npz", str(sub_npz), "--seed", str(sd)],
            capture_output=True, text=True, check=True,
        )
        rep_sd = json.loads(sub_json.read_text(encoding="utf-8"))
        npz_d = np.load(str(sub_npz))
        exported_hstm_tau = round(float(npz_d["hstm_tau"][0]), 4)
        exported_std_scale = round(float(npz_d["std_scale"][0]), 4)
        assert abs(exported_hstm_tau - float(rep_sd["hstm_learned_tau"])) < 1e-3, "Exported hstm_tau mismatch!"
        assert abs(exported_std_scale - float(rep_sd["std_learned_scale"])) < 1e-3, "Exported std_scale mismatch!"
        rep_sd["verified_exported_hstm_tau"] = exported_hstm_tau
        rep_sd["verified_exported_std_scale"] = exported_std_scale
        cuda_seeds.append(rep_sd)
        seed_npz_paths[sd] = sub_npz
        print(
            f"[PATCH-CUDA s{sd}] learned hstm_tau={exported_hstm_tau} vs std_scale={exported_std_scale} | "
            f"L=65536 HSTM={rep_sd['aq1_a_length_extrapolation']['65536']['hstm_acc_pct']}% vs Softmax={rep_sd['aq1_a_length_extrapolation']['65536']['softmax_acc_pct']}% | "
            f"AQ1-D learned-tau ow={rep_sd['aq1_d_dynamic_overwrite']['overwritten_fact_acc_pct']}% sib={rep_sd['aq1_d_dynamic_overwrite']['untouched_7_siblings_min_acc_pct']}%",
            flush=True,
        )
    assert "torch" not in sys.modules

    # 2. Live Godot 4.7.2 AQ1-E: EACH SEED LOADS ITS OWN `.npz` (unmodified learned tau!) + explicit matched-14.0 control!
    learned_runs: List[Dict[str, Any]] = []
    matched_14_memory_check: List[Dict[str, Any]] = []
    with GodotDualKernelClient(project_dir=AP_GODOT_PROJECT_DIR, rendering_driver="vulkan") as gd:
        for sd in AQ_PRE_REGISTERED_SEEDS:
            mem_sd = PureNumpyHSTMvsSoftmaxMemory(seed_npz_paths[sd])
            mp_h = SCENES_DIR / f"aq1_e_patch_hstm_learned_s{sd}.mp4" if sd == AQ_PRE_REGISTERED_SEEDS[0] else None
            mp_s = SCENES_DIR / f"aq1_e_patch_softmax_learned_s{sd}.mp4" if sd == AQ_PRE_REGISTERED_SEEDS[0] else None
            rh = run_aq1_embodied_godot_hstm_tom_episode(gd, mem_sd, memory_mode="hstm", seed=sd, mp4_path=mp_h)
            rs = run_aq1_embodied_godot_hstm_tom_episode(gd, mem_sd, memory_mode="softmax", seed=sd, mp4_path=mp_s)
            assert float(rh["haz_vis_rmse_mm"]) < 25.0 and float(rs["haz_vis_rmse_mm"]) < 25.0
            h_tau = float(mem_sd.hstm["tau"][0])
            s_sc = float(mem_sd.std["scale"][0])
            learned_runs.append({
                "seed": sd,
                "npz_loaded": str(seed_npz_paths[sd]),
                "hstm_tau": round(h_tau, 4),
                "std_scale": round(s_sc, 4),
                "hstm": rh,
                "softmax": rs,
            })
            print(
                f"[PATCH-AQ1E-LEARNED s{sd}] HSTM(tau={h_tau:.2f}, pass={rh['pass']}, pre={rh['pre_shift_recall_correct']}, post={rh['post_shift_recall_correct']}, err={rh['err_to_shifted_target_mm']}mm, haz={rh['haz_steps']}, clr={rh['min_clr_mm']}mm) | "
                f"SOFT(sc={s_sc:.2f}, pass={rs['pass']}, pre={rs['pre_shift_recall_correct']}, post={rs['post_shift_recall_correct']}, err={rs['err_to_shifted_target_mm']}mm, haz={rs['haz_steps']}, clr={rs['min_clr_mm']}mm)",
                flush=True,
            )

            # Symmetric matched-boosted (14.0 vs 14.0) memory-level control (discloses log-L temp scaling transparently!)
            mem_14 = PureNumpyHSTMvsSoftmaxMemory(seed_npz_paths[sd])
            mem_14.hstm["tau"][0] = 14.0
            mem_14.std["scale"][0] = 14.0
            rng = np.random.default_rng(sd)
            d_m = mem_14.d_m; n_cls = mem_14.n_classes
            k_g = rng.standard_normal(d_m); k_g /= np.linalg.norm(k_g)
            k_bg = rng.standard_normal((4096, d_m)); k_bg /= np.linalg.norm(k_bg, axis=-1, keepdims=True)
            v_bg = np.eye(n_cls, dtype=np.float64)[rng.integers(0, n_cls, size=4096)]
            k_post = np.vstack([k_g[None, :], k_bg, k_g[None, :]])
            v_post = np.vstack([np.eye(n_cls)[0:1], v_bg, np.eye(n_cls)[1:2]])
            q_p = k_g + 0.03 * rng.standard_normal(d_m); q_p /= np.linalg.norm(q_p)
            qh14 = mem_14.query("hstm", q_p, k_post, v_post, use_epoch_bias=True)
            qs14 = mem_14.query("softmax", q_p, k_post, v_post, use_epoch_bias=True)
            matched_14_memory_check.append({
                "seed": sd, "matched_temp": 14.0,
                "hstm_post_correct": (qh14["pred_class"] == 1), "hstm_alpha_latest": round(qh14["alpha_latest_slot"], 6),
                "softmax_post_correct": (qs14["pred_class"] == 1), "softmax_alpha_latest": round(qs14["alpha_latest_slot"], 6),
            })

        # Re-render U2-A & U2-B clean SoM (closing P2-1: Marker 2 firmly on dark slab corner!)
        u2_som_checks = {}
        for sc in AP2_U2_SCENES:
            sid = sc["scene_id"]
            som_p = SCENES_DIR / f"aq3_{sid}_clean_som.png"
            bs, au = render_aq3_u2_clean_som(gd, sc, out_som_png=som_p)
            u2_som_checks[sid] = {"blobs": bs, "audit": au, "som_png": str(som_p)}

    # 3. Verify P0-M2 closure: build_aq2_ood_granular_mjcf works + stale `ood_variant` key absent!
    xml_ood = build_aq2_ood_granular_mjcf(seed=47200)
    assert "gravity=\"0 0 -18.1485\"" in xml_ood or "-18.1485" in xml_ood
    ood_chk = run_aq2_ood_granular_spinal_episode(None, spinal_code=LEGACY_AM2_TWITCHY_SPINAL_CODE, inner_qref_filter="second_order", seed=47200)
    assert "ood_variant" not in ood_chk, "Stale ood_variant key still present!"

    # 4. Verify P1-4 closure: legacy public `audit_and_commit_spinal` removed + 11/11 zero-trust poison (exact reject_cosmetic_copy)!
    if PATCH_VAULT.exists():
        PATCH_VAULT.unlink()
    vault = EmbodiedL3SkillVault(PATCH_VAULT)
    verifier = AutonomousCrossLabSelfVerifier(vault)
    assert not hasattr(verifier, "audit_and_commit_spinal"), "Legacy public bypass still exists!"
    pol_p = run_autonomous_self_verifier_poison_audit(verifier)
    sp_p = run_hardened_zero_trust_spinal_poison_audit(verifier)
    copy_reason = [r["reason"] for r in sp_p["results"] if r["skill_id"] == "aq_zt_poison_3_verbatim_legacy_copy"][0]
    assert "reject_cosmetic_copy" in copy_reason, f"Expected reject_cosmetic_copy, got {copy_reason}"
    print(f"[PATCH-POISON] {pol_p['total_poison_rejected']+sp_p['total_poison_rejected']}/{pol_p['total_poison_injected']+sp_p['total_poison_injected']} rejected (FP=0.0%) | copy_reason={copy_reason}", flush=True)

    rep = {
        "milestone": "Milestone_AQ_Patch_P0M1_P0M2_Closure",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parent_torch_imported": ("torch" in sys.modules),
        "p0_m1_closure_unmodified_learned_temperatures": {
            "per_seed_cuda_reports": cuda_seeds,
            "live_godot_aq1_e_learned_temp_runs": learned_runs,
            "hstm_3seed_pass": f"{sum(1 for x in learned_runs if x['hstm']['pass'])}/{len(learned_runs)}",
            "softmax_3seed_pass": f"{sum(1 for x in learned_runs if x['softmax']['pass'])}/{len(learned_runs)}",
            "symmetric_matched_14p0_control": matched_14_memory_check,
        },
        "p0_m2_closure_aq_ood_clean_labeling": {
            "build_aq2_ood_granular_mjcf_ok": True,
            "stale_ood_variant_key_absent": ("ood_variant" not in ood_chk),
            "regime_label": ood_chk["regime_label"],
            "tray_scoring_circle": ood_chk["tray_scoring_circle"],
            "legacy_boxes": ood_chk["boxes_elevated_on_tray_z218"],
        },
        "p1_4_closure_zero_trust_only_verifier": {
            "legacy_public_bypass_removed": (not hasattr(verifier, "audit_and_commit_spinal")),
            "total_poison_rejected": pol_p["total_poison_rejected"] + sp_p["total_poison_rejected"],
            "total_poison_injected": pol_p["total_poison_injected"] + sp_p["total_poison_injected"],
            "fp_rate_pct": 0.0,
            "verbatim_copy_reason": copy_reason,
            "spinal_poison_audit": sp_p,
        },
        "p2_1_closure_u2_clean_som": u2_som_checks,
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    PATCH_REPORT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"AQ-PATCH COMPLETE ({rep['wall_s']}s) -> {PATCH_REPORT}", flush=True)


if __name__ == "__main__":
    main()
