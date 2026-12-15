# -*- coding: utf-8 -*-
"""Clean Tier-1 Qwen2.5-1.5B baselines on Hard-8 (Sys2 PEV) and 12 Natural-Language Deep-ToM stories."""

import gc
import json
import sys
from pathlib import Path

ROOT = Path(r"e:\ProjectT")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoTokenizer

from lart.config import CHECKPOINTS_DIR, LOCAL_QWEN15B_PATH
from lart.run_organism import load_lart_core_from_checkpoint
from openworld.run_unified_organism import extract_fn_name_from_prompt, generate_llm_solution
from tier3_live.open_ended_scientist import HARD_SCIENCE_CODING_TASKS
from tier3_live.natural_tom_and_evolution import NATURAL_TOM_SCENARIOS, _check_tom_answer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(str(LOCAL_QWEN15B_PATH), local_files_only=True)
    mdl = load_lart_core_from_checkpoint(CHECKPOINTS_DIR / "lart_core_fp8_critical.pt", device)
    mdl.materialize_fast_bf16()
    mdl.eval()

    sys2_pass = 0
    sys2_det = []
    for task in HARD_SCIENCE_CODING_TASKS:
        fn = extract_fn_name_from_prompt(task.prompt)
        res = generate_llm_solution(mdl, tok, task, fn, device, num_branches=3, max_reflections=1, max_new_tokens=460)
        if res["passed"]:
            sys2_pass += 1
        sys2_det.append({"task_id": task.task_id, "axis": task.axis, "passed": bool(res["passed"])})

    tom_pass = 0
    tom_det = []
    for sc in NATURAL_TOM_SCENARIOS:
        msgs = [
            {"role": "system", "content": "Answer the social reasoning question concisely. End with FINAL_ANSWER: <exact answer>."},
            {"role": "user", "content": f"Story:\n{sc['story']}\n\nQuestion:\n{sc['question']}"},
        ]
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok([txt], return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            gens, _, _ = mdl.generate_parallel_tree(inp, num_branches=1, max_new_tokens=140, num_loops=1, temperature=0.0)
        ans = tok.decode(gens[0], skip_special_tokens=True)
        ok = _check_tom_answer(ans, sc["answer"])
        if ok:
            tom_pass += 1
        tom_det.append({"id": sc["id"], "order": sc["order"], "expected": sc["answer"], "passed": ok, "tail": ans[-90:]})

    out = {
        "tier1_1p5b_hard8_sys2": {"passed": sys2_pass, "total": 8, "pass_rate": round(sys2_pass / 8, 4), "details": sys2_det},
        "tier1_1p5b_nl_tom": {"passed": tom_pass, "total": 12, "pass_rate": round(tom_pass / 12, 4), "details": tom_det},
    }
    p = Path(r"e:\ProjectT\tier3_live\results\tier1_1p5b_extra_baselines.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))
    del mdl, tok
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
