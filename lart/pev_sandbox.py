"""
PEV Sandbox: Predict-Execute-Verify Deterministic Neuro-Symbolic External Cortex.

Runs candidate Python solutions in an isolated subprocess with hard timeout,
validates against deterministic unit tests / property checks, extracts exact
error signatures for online TTT fast-weight reflection and causal memory,
and enforces the Verifiable-Only Gate (zero hallucinated trajectories enter Sleep!).
"""
from __future__ import annotations
import ast
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple


FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "shutil", "socket", "http", "urllib",
    "requests", "ctypes", "multiprocessing", "signal", "pathlib", "winreg",
}


@dataclass
class VerificationResult:
    passed: bool
    passed_tests: int
    total_tests: int
    stdout: str
    error_type: str
    error_message: str
    elapsed_ms: float
    extracted_code: str

    @property
    def reward(self) -> float:
        if self.total_tests <= 0:
            return 1.0 if self.passed else 0.0
        base = self.passed_tests / self.total_tests
        return 1.0 if self.passed else round(0.5 * base, 4)


def extract_python_code(text: str) -> str:
    """Extract the most likely Python code block from model generation."""
    # Prefer explicit ```python ... ``` fenced blocks
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Pick the last substantial block (models often draft then finalize)
        for blk in reversed(blocks):
            if "def " in blk or "return " in blk:
                return blk.strip()
        return blocks[-1].strip()

    # Fallback: find from first 'def ' or 'import ' onward
    lines = text.splitlines()
    start_idx = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*(?:def |from |import )", ln):
            start_idx = i
            break
    if start_idx is not None:
        code_lines = []
        for ln in lines[start_idx:]:
            if ln.strip().startswith("```"):
                break
            code_lines.append(ln)
        return "\n".join(code_lines).strip()
    return text.strip()


def static_safety_check(code: str) -> Tuple[bool, str]:
    """Ensure candidate code parses cleanly and does not access OS/network/files."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"SyntaxError: {e.msg} (line {e.lineno})"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"SecurityError: forbidden import '{root}'"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"open", "eval", "exec", "__import__", "compile", "input"}:
                return False, f"SecurityError: forbidden builtin '{node.func.id}'"
    return True, ""


def verify_python_solution(
    raw_output: str,
    test_harness: str,
    timeout_s: float = 3.0,
    helper_preamble: str = "",
) -> VerificationResult:
    """
    Execute candidate code against deterministic test_harness in an isolated Python process.
    test_harness must define a list `TESTS = [(name, fn), ...]` or run assertions and print
    `__LART_PASS__:<passed>/<total>`.
    """
    t0 = time.perf_counter()
    code = extract_python_code(raw_output)
    if not code:
        return VerificationResult(
            passed=False,
            passed_tests=0,
            total_tests=1,
            stdout="",
            error_type="EmptyCode",
            error_message="No Python code extracted from model output.",
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            extracted_code="",
        )

    ok, err = static_safety_check(code)
    if not ok:
        etype = err.split(":")[0]
        return VerificationResult(
            passed=False,
            passed_tests=0,
            total_tests=1,
            stdout="",
            error_type=etype,
            error_message=err,
            elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
            extracted_code=code,
        )

    runner_script = (
        "import math, collections, heapq, itertools, functools, bisect, re, json\n"
        + (helper_preamble + "\n" if helper_preamble else "")
        + code
        + "\n\n"
        + textwrap.dedent(test_harness)
        + "\n"
    )

    with tempfile.TemporaryDirectory(prefix="lart_pev_") as tmpdir:
        script_path = Path(tmpdir) / "solution_test.py"
        script_path.write_text(runner_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(script_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
                cwd=tmpdir,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()

            m = re.search(r"__LART_PASS__:(\d+)/(\d+)", stdout)
            if m:
                passed_n, total_n = int(m.group(1)), int(m.group(2))
                all_ok = (proc.returncode == 0) and (passed_n == total_n) and (total_n > 0)
                if all_ok:
                    return VerificationResult(
                        passed=True,
                        passed_tests=passed_n,
                        total_tests=total_n,
                        stdout=stdout,
                        error_type="",
                        error_message="",
                        elapsed_ms=elapsed_ms,
                        extracted_code=code,
                    )
                err_msg = stderr or stdout
                return VerificationResult(
                    passed=False,
                    passed_tests=passed_n,
                    total_tests=total_n,
                    stdout=stdout,
                    error_type="TestFailure",
                    error_message=err_msg[-400:],
                    elapsed_ms=elapsed_ms,
                    extracted_code=code,
                )

            if proc.returncode == 0:
                return VerificationResult(
                    passed=True,
                    passed_tests=1,
                    total_tests=1,
                    stdout=stdout,
                    error_type="",
                    error_message="",
                    elapsed_ms=elapsed_ms,
                    extracted_code=code,
                )
            # Parse exception type from last traceback line
            last_line = stderr.splitlines()[-1] if stderr else "RuntimeError: non-zero exit"
            etype = last_line.split(":")[0].strip() if ":" in last_line else "RuntimeError"
            return VerificationResult(
                passed=False,
                passed_tests=0,
                total_tests=1,
                stdout=stdout,
                error_type=etype,
                error_message=stderr[-400:],
                elapsed_ms=elapsed_ms,
                extracted_code=code,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(
                passed=False,
                passed_tests=0,
                total_tests=1,
                stdout="",
                error_type="TimeoutError",
                error_message=f"Execution exceeded {timeout_s}s limit (possible infinite loop or slow complexity).",
                elapsed_ms=round((time.perf_counter() - t0) * 1000, 2),
                extracted_code=code,
            )
