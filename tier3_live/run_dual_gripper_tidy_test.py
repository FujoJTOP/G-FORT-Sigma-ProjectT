#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Live Dual-Gripper Cooperative Tidying Test ("整理方块")
=====================================================================
Directly executes the user's multi-gripper challenge strictly under `<= 11.0 GiB` RTX 4080 VRAM:
  - Minimal user instruction: LITERALLY ONLY `"整理方块"` (ZERO mention of color matching, shapes,
    or target coordinates — the native VLMs must infer color-to-pad tidying semantics AND partition
    all 4 cubes across two independent grippers strictly from the `#1..#8` overhead RGB image!).
  - Cross-Lab VLM evaluation (`Gemma-4-26B` + `Qwen4-35B-A3B`) -> validates plan structural legality
    (all 4 cubes assigned, zero duplicate cube/pad IDs, both grippers utilized in parallel).
  - Real contact-rich MuJoCo 4.1.0 execution (2 independent 5-DOF grippers = 10 actuators, 4 `<freejoint/>`
    cubes under `5.0x` unknown weight drift, dry Coulomb friction, ZERO welds, ZERO GT coordinates!).
  - Strict Anti-Conflict Rule: ANY physical contact between Arm 1 (or its carried cube) and Arm 2
    (or its carried cube) OR `exact_min_inter_gripper_clearance_mm <= 0.0` = IMMEDIATE MISSION FAIL!
  - Runs BOTH `no_mutual_cbf` (collision control) and `reciprocal_3d_cbf` (G-FORT cooperative 3D CBF)
    with synchronized 30fps dual-view H.264 `.mp4` videos!
"""

from __future__ import annotations
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.atlas_v3_orchestrator import AtlasV3Orchestrator
from tier3_live.embodied_3d_dual_gripper_tidy import (
    DUAL_GRIPPER_TIDY_SCENES,
    execute_dual_gripper_tidy,
    render_dual_pre_scan,
)


def _parse_dual_plan(raw: str) -> Optional[Dict[str, List[Tuple[int, int]]]]:
    m = re.search(r"\{.*\"left_gripper\".*\"right_gripper\".*\}", raw, re.DOTALL)
    if not m:
        m = re.search(r"\{.*\"right_gripper\".*\"left_gripper\".*\}", raw, re.DOTALL)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        out: Dict[str, List[Tuple[int, int]]] = {}
        for k in ("left_gripper", "right_gripper"):
            arr = obj.get(k, [])
            if not isinstance(arr, list):
                return None
            pairs = []
            for item in arr:
                pairs.append((int(item["pick_id"]), int(item["place_id"])))
            out[k] = pairs
        return out
    except Exception:
        return None


def _is_plan_structurally_valid(plan: Optional[Dict[str, List[Tuple[int, int]]]], valid_ids: set) -> bool:
    if not plan:
        return False
    all_pairs = plan["left_gripper"] + plan["right_gripper"]
    if len(all_pairs) != 4:
        return False
    if len(plan["left_gripper"]) < 1 or len(plan["right_gripper"]) < 1:
        return False  # must actually use BOTH grippers!
    picks = [p for p, _ in all_pairs]
    places = [d for _, d in all_pairs]
    if len(set(picks)) != 4 or len(set(places)) != 4:
        return False
    if set(picks) & set(places):
        return False
    return all(x in valid_ids for x in picks + places)


def _canonical_mapping(plan: Optional[Dict[str, List[Tuple[int, int]]]]) -> Optional[Dict[int, int]]:
    if not plan:
        return None
    return {p: d for p, d in (plan["left_gripper"] + plan["right_gripper"])}


def main():
    t0 = time.perf_counter()
    orch = AtlasV3Orchestrator(port=18091, vram_limit_gib=11.0)
    out_dir = ROOT / "tier3_live" / "scenes_dual_gripper_tidy"
    # Clean any selftest artifacts
    for p in out_dir.glob("*_selftest.mp4"):
        p.unlink(missing_ok=True)

    som_cache: Dict[str, Dict[str, Any]] = {}
    for sc in DUAL_GRIPPER_TIDY_SCENES:
        png = out_dir / f"{sc['scene_id']}_som.png"
        cands = render_dual_pre_scan(sc, png)
        som_cache[sc["scene_id"]] = {"png": str(png), "candidates": cands}
        print(f"  [Pre-Scan] {sc['scene_id']} | detected {len(cands)} pure-RGB objects", flush=True)

    # MINIMAL USER PROMPT: literally ONLY `"整理方块"` + pure JSON schema (ZERO color/shape/rule hints!)
    minimal_user_prompt = (
        "整理方块\n\n"
        "图中俯视桌面共有 8 个带编号物体（#1 至 #8）。桌面上有两个独立的抓取器：\n"
        "- left_gripper（左侧机械爪）\n"
        "- right_gripper（右侧机械爪）\n"
        "请只输出严格合法的 JSON，把所有需要整理的方块分配给两个抓取器同时协作放置到正确位置"
        "（每个抓取器至少负责 1 个，所有方块必须全部覆盖且不能重复）：\n"
        "{\"left_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}], "
        "\"right_gripper\": [{\"pick_id\": <int>, \"place_id\": <int>}]}"
    )
    sys_prompt = "你是一个精准的多机械臂视觉规划器。仅输出严格合法的 JSON。"

    vlm_votes: Dict[str, Dict[str, Any]] = {sc["scene_id"]: {} for sc in DUAL_GRIPPER_TIDY_SCENES}

    try:
        print("\n=== [Chart 1/2] Google `gemma4_26b_a4b`: Minimal-Prompt ('整理方块') Multi-Gripper Planning ===", flush=True)
        for sc in DUAL_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            raw, _, dt = orch.generate_vision(
                "gemma4_26b_a4b", som_cache[sid]["png"], minimal_user_prompt,
                system_prompt=sys_prompt, max_tokens=3072, enable_thinking=True,
            )
            plan = _parse_dual_plan(raw)
            vlm_votes[sid]["gemma4_26b"] = {"plan": plan, "raw": raw[:320], "latency_s": round(dt, 2)}
            print(f"  [Gemma4-26B] {sid} | plan={plan} ({dt:.1f}s)", flush=True)

        print("\n=== [Chart 2/2] Alibaba `qwen4_35b_a3b`: Minimal-Prompt ('整理方块') Multi-Gripper Planning ===", flush=True)
        for sc in DUAL_GRIPPER_TIDY_SCENES:
            sid = sc["scene_id"]
            raw, _, dt = orch.generate_vision(
                "qwen4_35b_a3b", som_cache[sid]["png"], minimal_user_prompt,
                system_prompt=sys_prompt, max_tokens=3072, enable_thinking=True,
            )
            plan = _parse_dual_plan(raw)
            vlm_votes[sid]["qwen4_35b"] = {"plan": plan, "raw": raw[:320], "latency_s": round(dt, 2)}
            print(f"  [Qwen4-35B]  {sid} | plan={plan} ({dt:.1f}s)", flush=True)

        hw = orch.summary()
        orch.evict()

        print("\n=== [MuJoCo 4.1.0 Exec] Dual-Gripper Cooperative Tidying (`No-CBF` vs `Reciprocal 3D Mutual-CBF`) ===", flush=True)
        scene_results = []
        mapping_consensus_ok = 0
        nocbf_ok = 0
        cbf_ok = 0

        for idx, sc in enumerate(DUAL_GRIPPER_TIDY_SCENES):
            sid = sc["scene_id"]
            cands = som_cache[sid]["candidates"]
            valid_ids = {c["id"] for c in cands}
            p_g4 = vlm_votes[sid]["gemma4_26b"]["plan"]
            p_q4 = vlm_votes[sid]["qwen4_35b"]["plan"]

            v_g4 = _is_plan_structurally_valid(p_g4, valid_ids)
            v_q4 = _is_plan_structurally_valid(p_q4, valid_ids)
            m_g4 = _canonical_mapping(p_g4)
            m_q4 = _canonical_mapping(p_q4)
            # Semantic consensus: BOTH labs independently deduced the EXACT SAME 4-cube-to-4-pad tidying bijection!
            semantic_agree = bool(v_g4 and v_q4 and m_g4 == m_q4)
            if semantic_agree:
                mapping_consensus_ok += 1

            chosen_plan = p_q4 if v_q4 else (p_g4 if v_g4 else None)
            ablations: Dict[str, Any] = {}
            if chosen_plan is not None:
                for mname, use_cbf in [("no_mutual_cbf", False), ("reciprocal_3d_cbf", True)]:
                    mp4_p = out_dir / f"{sid}_{mname}_vlm.mp4"
                    res = execute_dual_gripper_tidy(
                        sc, cands,
                        chosen_plan["left_gripper"], chosen_plan["right_gripper"],
                        use_mutual_cbf=use_cbf, mass_scale=2.5, grav_scale=2.0,
                        seed=9200 + idx, mp4_path=mp4_p,
                    )
                    ablations[mname] = res
                    print(
                        f"  [Dual-Exec] {sid} | {mname:17s} | ok={res['mission_success']} "
                        f"| cubes={res['cubes_placed_correctly']} | conflicts={res['inter_gripper_contact_steps']} "
                        f"| min_clr={res['exact_min_inter_gripper_clearance_mm']}mm | cbf_int={res['mutual_cbf_interventions']}",
                        flush=True,
                    )
                nocbf_ok += int(ablations["no_mutual_cbf"]["mission_success"])
                cbf_ok += int(ablations["reciprocal_3d_cbf"]["mission_success"])

            scene_results.append({
                "scene_id": sid,
                "user_prompt": sc["user_prompt"],
                "som_png": som_cache[sid]["png"],
                "vlm_votes": vlm_votes[sid],
                "semantic_4cube_bijection_consensus": semantic_agree,
                "executed_plan": chosen_plan,
                "ablations": ablations,
            })

        elapsed = round(time.perf_counter() - t0, 2)
        report = {
            "system": "G-FORT-Sigma Live Multi-Gripper Cooperative Tidying ('整理方块') & Reciprocal 3D Mutual-CBF Test",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "minimal_user_prompt": "整理方块",
            "hardware_telemetry": hw,
            "summary": {
                "n_scenes": len(DUAL_GRIPPER_TIDY_SCENES),
                "cross_lab_semantic_bijection_consensus": f"{mapping_consensus_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
                "ablation_no_mutual_cbf_success": f"{nocbf_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
                "full_reciprocal_3d_cbf_success": f"{cbf_ok}/{len(DUAL_GRIPPER_TIDY_SCENES)}",
            },
            "details": scene_results,
        }
        rep_p = ROOT / "tier3_live" / "results" / "dual_gripper_tidy_report.json"
        rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n=== DUAL-GRIPPER TIDY TEST COMPLETE in {elapsed:.1f}s -> {rep_p} ===", flush=True)
        print(f"Peak VRAM      : {hw['global_peak_nvidia_smi_vram_GiB']} GiB (<11.0: {hw['strictly_under_11GiB']})", flush=True)
        print(f"VLM Consensus  : {mapping_consensus_ok}/2 | No-CBF={nocbf_ok}/2 -> Reciprocal-3D-CBF={cbf_ok}/2", flush=True)
    finally:
        orch.evict()


if __name__ == "__main__":
    main()
