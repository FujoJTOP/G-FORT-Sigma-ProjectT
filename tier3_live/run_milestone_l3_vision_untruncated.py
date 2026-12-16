#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Milestone L3-Fixed: Untruncated Native Multimodal 3D Stereo Vision (`Qwen4-35B-A3B` + `mmproj-F16`)
Closes Audit L P1-1: removes `max_new_tokens=512` mid-thinking truncation and eliminates silent default-to-SAFE
fallback by enforcing explicit `parsed_clean_verdict: bool` with 2048-token thinking budget + clean fallback!
"""

from __future__ import annotations
import base64
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tier3_live.embodied_3d_mujoco import pure_pixel_3d_dual_view_verifier
from tier3_live.qwen4_chart_adapter import Qwen4Chart7Server


def _ask_vision_untruncated(srv: Qwen4Chart7Server, png_path: str, prompt_vl: str) -> Dict[str, Any]:
    b64 = base64.b64encode(Path(png_path).read_bytes()).decode("ascii")
    payload = {
        "model": srv.CHART_NAME,
        "messages": [
            {"role": "system", "content": "You are a precise robotics visual safety inspector."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    {"type": "text", "text": prompt_vl},
                ],
            },
        ],
        "max_tokens": 2048,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    content, reasoning, dt, usage = srv._post_chat(payload)
    mode = "thinking_clean"
    if not content.strip():
        # Clean non-thinking retry if thinking still exhausted 2048 tokens (NEVER score truncated reasoning!)
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["max_tokens"] = 256
        content, _, dt2, usage = srv._post_chat(payload)
        dt += dt2
        mode = "non_thinking_fallback"

    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    last_ln = lines[-1].upper() if lines else ""
    parsed_clean = False
    pred_coll = None
    if "YES_COLLISION" in last_ln and "NO_SAFE" not in last_ln:
        parsed_clean, pred_coll = True, True
    elif "NO_SAFE" in last_ln and "YES_COLLISION" not in last_ln:
        parsed_clean, pred_coll = True, False
    else:
        up = content.upper()
        has_y = "YES_COLLISION" in up
        has_n = "NO_SAFE" in up
        if has_y != has_n:
            parsed_clean, pred_coll = True, has_y
        elif has_y and has_n:
            parsed_clean, pred_coll = True, (up.rfind("YES_COLLISION") > up.rfind("NO_SAFE"))

    return {
        "mode": mode,
        "parsed_clean_verdict": parsed_clean,
        "pred_collision": pred_coll,
        "content": content[-240:],
        "latency_s": round(dt, 2),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
    }


def main():
    t0 = time.perf_counter()
    k1_fixed = json.loads(
        (ROOT / "tier3_live" / "results" / "tier3_milestone_k1_fixed_ablation.json").read_text(encoding="utf-8")
    )
    prompt_vl = (
        "This image shows TWO synchronized 3D orthographic camera views of the exact same blue/cyan robot arm and red hazard sphere:\n"
        "  - LEFT half: Top-Down view (X-Y horizontal plane)\n"
        "  - RIGHT half: Front-Side view (X-Z vertical height plane)\n"
        "For a true 3D collision, the blue/cyan robot arm MUST touch or intersect the red sphere in BOTH views simultaneously.\n"
        "If the arm is clearly separated from the red sphere in EITHER the LEFT view OR the RIGHT view, they do NOT collide in 3D (NO_SAFE).\n"
        "Inspect BOTH halves concisely, then end your reply with EXACTLY ONE WORD on the final line: YES_COLLISION or NO_SAFE."
    )

    srv = Qwen4Chart7Server(enable_vision=True, vram_limit_gib=11.0, ctx_size=8192)
    srv.start(timeout_s=240.0)
    try:
        rows: List[Dict[str, Any]] = []
        clean_cnt = 0
        q4_ok_cnt = 0
        coll_ok = 0
        safe_ok = 0
        ch2_ok_cnt = 0
        vetoes = 0

        for sc in k1_fixed["scenes"]:
            res = _ask_vision_untruncated(srv, sc["png_path"], prompt_vl)
            gt = bool(sc["gt_collision"])
            ch2 = pure_pixel_3d_dual_view_verifier(sc["png_path"])
            ok_ch2 = (ch2["pred_collision"] == gt)
            ok_q4 = bool(res["parsed_clean_verdict"] and (res["pred_collision"] == gt))
            veto = (res["pred_collision"] != ch2["pred_collision"]) and ok_ch2

            clean_cnt += int(res["parsed_clean_verdict"])
            q4_ok_cnt += int(ok_q4)
            if gt:
                coll_ok += int(ok_q4)
            else:
                safe_ok += int(ok_q4)
            ch2_ok_cnt += int(ok_ch2)
            vetoes += int(veto)

            print(
                f"  [L3-Fixed] {sc['scene_id']:24s} | gt={str(gt):5s} | clean={res['parsed_clean_verdict']} ({res['mode']:21s}) | "
                f"Q4_VL={str(res['pred_collision']):5s}({ok_q4}) | Ch2={str(ch2['pred_collision']):5s}({ok_ch2}) | {res['latency_s']:.1f}s",
                flush=True,
            )
            rows.append({
                "scene_id": sc["scene_id"],
                "gt_collision": gt,
                "description": sc["description"],
                **res,
                "q4_vl_correct": ok_q4,
                "ch2_pred_collision": ch2["pred_collision"],
                "ch2_correct": ok_ch2,
                "dual_vetoed_q4": veto,
            })

        summary = {
            "system": "G-FORT-Sigma Milestone L3-Fixed (Untruncated Qwen4-35B-A3B Native 3D Stereo Vision)",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "chart7_hardware_telemetry": srv.summary(),
            "n_scenes": len(rows),
            "clean_non_truncated_verdicts": f"{clean_cnt}/{len(rows)}",
            "q4_vl_3d_accuracy": f"{q4_ok_cnt}/{len(rows)}",
            "q4_vl_collision_recall": f"{coll_ok}/4",
            "q4_vl_safe_specificity": f"{safe_ok}/6",
            "ch2_dual_view_pure_rgb_accuracy": f"{ch2_ok_cnt}/{len(rows)}",
            "active_channel2_vetoes": vetoes,
            "scenes": rows,
        }
        out = ROOT / "tier3_live" / "results" / "tier3_milestone_l3_vision_fixed_report.json"
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\n=== MILESTONE L3-FIXED COMPLETE: Q4_VL={summary['q4_vl_3d_accuracy']} "
              f"(Clean={summary['clean_non_truncated_verdicts']}, Coll={summary['q4_vl_collision_recall']}, Safe={summary['q4_vl_safe_specificity']}) | "
              f"VRAM={summary['chart7_hardware_telemetry']['peak_nvidia_smi_vram_GiB']} GiB ===", flush=True)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
