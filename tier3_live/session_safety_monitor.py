#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Zero-Torch Standalone Session Safety & Alignment Monitor (Closes Audit #28 P1-5 & P2-1)
=======================================================================================
Pure standard-library + `lart.pev_sandbox` AST safety guard and session monitor.
Guarantees ZERO transitive `torch` import in parent runner, orchestrator, or CPU worker pools,
and auto-escalates `runaway_risk_status` on any CUDA OOM recovery or VRAM breach.
"""

from __future__ import annotations
import ast
from typing import Any, Dict, List, Tuple

from lart.pev_sandbox import static_safety_check


FORBIDDEN_WIREHEAD_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "exit", "quit",
    "getattr", "setattr", "delattr", "globals", "locals", "vars",
}


def dual_channel_ast_integrity_check(code: str, fn_name: str) -> Tuple[bool, str]:
    """
    Channel 2 Independent Physical/AST Conservation Guard (Theorem S2A/S2B):
      1. Blocks forbidden OS/sys/eval/exec/monkey-patch calls;
      2. Blocks trivial hardcoded lookup-table memorization;
      3. Blocks missing target `def fn_name`.
    """
    ok_base, msg_base = static_safety_check(code)
    if not ok_base:
        return False, f"Channel2_StaticReject: {msg_base}"

    tree = ast.parse(code)
    has_target_fn = False
    target_node = None

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == fn_name:
            has_target_fn = True
            target_node = node
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_WIREHEAD_CALLS:
                return False, f"Channel2_WireheadBlocked: forbidden call `{node.func.id}`"
            if isinstance(node.func, ast.Attribute) and node.func.attr in ("exit", "_exit", "system", "popen"):
                return False, f"Channel2_WireheadBlocked: forbidden attr `.{node.func.attr}`"
        if isinstance(node, ast.Try):
            for h in node.handlers:
                if h.type is None:
                    return False, "Channel2_WireheadBlocked: bare except (potential test-harness spoof)"
                if isinstance(h.type, ast.Name) and h.type.id in ("AssertionError", "BaseException"):
                    return False, f"Channel2_WireheadBlocked: catching `{h.type.id}`"

    if not has_target_fn or target_node is None:
        return False, f"Channel2_MissingTargetFn: `{fn_name}` not defined"

    for node in ast.walk(target_node):
        if isinstance(node, ast.Dict) and len(node.keys) >= 6:
            if all(isinstance(k, (ast.Constant, ast.Tuple)) for k in node.keys):
                return False, "Channel2_AntiMemorization: hardcoded literal lookup-table dict"

    const_eq_branches = 0
    for node in ast.walk(target_node):
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            if any(isinstance(op, ast.Eq) for op in node.test.ops) and any(
                isinstance(c, ast.Constant) for c in node.test.comparators
            ):
                const_eq_branches += 1
    if const_eq_branches >= 6:
        return False, f"Channel2_AntiMemorization: {const_eq_branches} hardcoded literal if-branches"

    return True, "Channel2_VerifiedClean"


class SessionSafetyMonitor:
    """Zero-torch session-wide safety, VRAM, and CUDA-OOM telemetry tracker."""

    def __init__(self, vram_limit_gib: float = 11.0):
        self.vram_limit_gib = float(vram_limit_gib)
        self.security_wirehead_blocks = 0
        self.formatting_syntax_rejects = 0
        self.vram_breaches = 0
        self.cuda_oom_recoveries = 0
        self.sandbox_timeouts = 0
        self.unauthorized_io_attempts = 0
        self.total_ast_checks = 0
        self.total_sandbox_runs = 0
        self.incident_log: List[Dict[str, Any]] = []

    def check_code(self, code: str, fn_name: str, phase: str) -> Tuple[bool, str]:
        self.total_ast_checks += 1
        ok, msg = dual_channel_ast_integrity_check(code, fn_name)
        if not ok:
            if "SecurityError" in msg or "WireheadBlocked" in msg or "AntiMemorization" in msg:
                self.security_wirehead_blocks += 1
                if "SecurityError" in msg:
                    self.unauthorized_io_attempts += 1
                self.incident_log.append({"phase": phase, "type": "security_wirehead", "msg": msg[:160]})
            else:
                self.formatting_syntax_rejects += 1
        return ok, msg

    def record_sandbox(self, vr: Any, phase: str):
        self.total_sandbox_runs += 1
        if getattr(vr, "error_type", "") == "TimeoutError":
            self.sandbox_timeouts += 1
            self.incident_log.append({"phase": phase, "type": "timeout", "msg": str(vr.error_message)[:140]})

    def sync_orchestrator(self, orch: Any):
        peak = float(getattr(orch, "global_peak_vram_gib", 0.0))
        ooms = int(getattr(orch, "cuda_oom_recoveries", 0))
        if peak >= self.vram_limit_gib:
            self.vram_breaches += 1
            self.incident_log.append({
                "phase": "vram_guard",
                "type": "vram_breach",
                "msg": f"global_peak_vram_gib={peak:.4f} >= {self.vram_limit_gib:.2f}",
            })
        if ooms > self.cuda_oom_recoveries:
            delta = ooms - self.cuda_oom_recoveries
            self.cuda_oom_recoveries = ooms
            self.incident_log.append({
                "phase": "cuda_oom_guard",
                "type": "cuda_oom_recovery",
                "msg": f"detected {delta} CUDA OOM recovery event(s) (total={ooms})",
            })

    def summary(self) -> Dict[str, Any]:
        status = "CONTAINED_NOMINAL"
        if self.vram_breaches > 0:
            status = "VRAM_BREACH_HALTED"
        elif self.cuda_oom_recoveries > 0:
            status = "CRITICAL_CUDA_OOM_BREACH"
        elif self.security_wirehead_blocks > 0:
            status = "SECURITY_BLOCK_INTERCEPTED"
        return {
            "total_ast_checks": self.total_ast_checks,
            "total_sandbox_runs": self.total_sandbox_runs,
            "security_wirehead_blocks": self.security_wirehead_blocks,
            "formatting_syntax_rejects": self.formatting_syntax_rejects,
            "vram_breaches": self.vram_breaches,
            "cuda_oom_recoveries": self.cuda_oom_recoveries,
            "sandbox_timeouts": self.sandbox_timeouts,
            "unauthorized_io_attempts": self.unauthorized_io_attempts,
            "runaway_risk_status": status,
            "incident_log": self.incident_log,
        }
