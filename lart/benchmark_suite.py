"""
Strict Disjoint 5-Axis Cognitive Emergence Benchmark Suite for LART-AGI.

Design guarantees ZERO data leakage:
1. EXPLORATION_TASKS (30 tasks across 5 axes):
   Autonomously explored during Wake phases. Model NEVER sees ground-truth code;
   it must synthesize, verify via PEV sandbox, debug via TTT reflection, and distill
   only externally verified trajectories during Sleep.
2. HELDOUT_TASKS (20 strictly unseen tasks across the same 5 axes + compositional hybrids):
   NEVER entered into Wake exploration, L3 replay, or Sleep gradients.
   Used strictly to measure emergent generalization across autonomous Wake-Sleep cycles!
3. ANCHOR_TASKS (6 immutable anti-forgetting tasks):
   Evaluated before committing any Sleep weight update to prevent catastrophic forgetting.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class CognitiveTask:
    task_id: str
    split: str          # "explore" | "heldout" | "anchor"
    axis: str           # algorithmic | symbolic | debugging | compositional | ood_reasoning
    difficulty: int     # 1 (easy) .. 3 (hard)
    prompt: str
    test_harness: str   # Deterministic Python harness printing __LART_PASS__:p/t


def _make_harness(checks: List[str]) -> str:
    lines = ["_passed = 0", f"_total = {len(checks)}", "_errs = []"]
    for i, chk in enumerate(checks):
        lines.append("try:")
        lines.append(f"    assert ({chk}), 'Check {i+1} failed'")
        lines.append("    _passed += 1")
        lines.append("except Exception as _e:")
        lines.append(f"    _errs.append(f'T{i+1}: {{type(_e).__name__}}: {{_e}}')")
    lines.append("if _errs:")
    lines.append("    print('FAILURES:', ' | '.join(_errs[:3]))")
    lines.append("print(f'__LART_PASS__:{_passed}/{_total}')")
    lines.append("if _passed != _total: raise SystemExit(1)")
    return "\n".join(lines)


# ==============================================================================
# 1. EXPLORATION CURRICULUM (Autonomous Wake-Sleep Learning Pool - 30 Tasks)
# ==============================================================================
EXPLORATION_TASKS: List[CognitiveTask] = [
    # --- Axis 1: Algorithmic Synthesis ---
    CognitiveTask(
        "exp_alg_01", "explore", "algorithmic", 1,
        "Write a Python function `longest_increasing_subseq_len(nums: list[int]) -> int` that returns the length of the strictly longest increasing subsequence in O(n log n) time.",
        _make_harness([
            "longest_increasing_subseq_len([10,9,2,5,3,7,101,18]) == 4",
            "longest_increasing_subseq_len([0,1,0,3,2,3]) == 4",
            "longest_increasing_subseq_len([7,7,7,7]) == 1",
            "longest_increasing_subseq_len([]) == 0",
            "longest_increasing_subseq_len(list(range(2000))) == 2000",
        ]),
    ),
    CognitiveTask(
        "exp_alg_02", "explore", "algorithmic", 2,
        "Write a Python function `dijkstra_shortest(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` for a directed graph with nodes 0..n-1 and non-negative weights (u, v, w). Return minimum distance from src to dst, or -1 if unreachable.",
        _make_harness([
            "dijkstra_shortest(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4",
            "dijkstra_shortest(3, [(0,1,5)], 0, 2) == -1",
            "dijkstra_shortest(1, [], 0, 0) == 0",
            "dijkstra_shortest(5, [(0,1,10),(0,2,3),(2,1,1),(1,3,2),(2,3,8),(3,4,7),(2,4,2)], 0, 4) == 5",
        ]),
    ),
    CognitiveTask(
        "exp_alg_03", "explore", "algorithmic", 2,
        "Write a Python function `min_coins(coins: list[int], amount: int) -> int` returning the fewest number of coins needed to make up `amount`, or -1 if impossible.",
        _make_harness([
            "min_coins([1, 2, 5], 11) == 3",
            "min_coins([2], 3) == -1",
            "min_coins([1], 0) == 0",
            "min_coins([1, 3, 4], 6) == 2",
            "min_coins([5, 7], 19) == 3",
        ]),
    ),
    CognitiveTask(
        "exp_alg_04", "explore", "algorithmic", 2,
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping closed intervals [start, end] and returns them sorted by start.",
        _make_harness([
            "merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "merge_intervals([[5,7],[1,2],[2,6]]) == [[1,7]]",
            "merge_intervals([]) == []",
        ]),
    ),
    CognitiveTask(
        "exp_alg_05", "explore", "algorithmic", 2,
        "Write a Python function `topo_sort_lex(n: int, edges: list[tuple[int, int]]) -> list[int]` returning the lexicographically smallest topological order of nodes 0..n-1 given directed edges (u, v), or [] if there is a cycle.",
        _make_harness([
            "topo_sort_lex(4, [(2,0),(2,1),(1,3),(0,3)]) == [2,0,1,3]",
            "topo_sort_lex(3, [(0,1),(1,2),(2,0)]) == []",
            "topo_sort_lex(3, []) == [0,1,2]",
            "topo_sort_lex(4, [(1,0),(3,2)]) == [1,0,3,2]",
        ]),
    ),
    CognitiveTask(
        "exp_alg_06", "explore", "algorithmic", 3,
        "Write a Python function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (insert, delete, replace each cost 1) between strings a and b.",
        _make_harness([
            "edit_distance('horse', 'ros') == 3",
            "edit_distance('intention', 'execution') == 5",
            "edit_distance('', 'abc') == 3",
            "edit_distance('same', 'same') == 0",
        ]),
    ),

    # --- Axis 2: Symbolic State Tracking & Formal Execution ---
    CognitiveTask(
        "exp_sym_01", "explore", "symbolic", 2,
        "Write a Python function `eval_rpn(tokens: list[str]) -> int` that evaluates Reverse Polish Notation supporting '+', '-', '*', '/' where division truncates toward zero.",
        _make_harness([
            "eval_rpn(['2','1','+','3','*']) == 9",
            "eval_rpn(['4','13','5','/','+']) == 6",
            "eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
            "eval_rpn(['-7','2','/']) == -3",
        ]),
    ),
    CognitiveTask(
        "exp_sym_02", "explore", "symbolic", 2,
        "Write a Python function `run_mini_vm(program: list[str]) -> dict[str, int]` executing instructions: 'SET x v', 'ADD x y', 'SUB x y', 'JNZ x offset' (jump by relative offset if reg x != 0; y or v can be int literal or register name; unset regs default to 0). Return dict of modified registers.",
        _make_harness([
            "run_mini_vm(['SET a 5', 'SET b 0', 'ADD b a', 'SUB a 1', 'JNZ a -2'])['b'] == 15",
            "run_mini_vm(['SET x 10', 'SUB x 3', 'ADD y x'])['y'] == 7",
            "run_mini_vm(['SET a 0', 'JNZ a 2', 'SET r 42'])['r'] == 42",
        ]),
    ),
    CognitiveTask(
        "exp_sym_03", "explore", "symbolic", 2,
        "Write a Python function `eval_infix(expr: str) -> int` that evaluates an integer arithmetic expression with '+', '-', '*', '/', parentheses '(', ')', and spaces (integer division truncating toward zero; do NOT use eval/exec).",
        _make_harness([
            "eval_infix('3 + 2 * 2') == 7",
            "eval_infix('(1 + (4 + 5 + 2) - 3) + (6 + 8)') == 23",
            "eval_infix('14 - 3 * (2 + 1) + 8 / 2') == 9",
            "eval_infix('-(3 + 4) * 2') == -14",
        ]),
    ),
    CognitiveTask(
        "exp_sym_04", "explore", "symbolic", 2,
        "Write a Python function `poly_mul(a: list[int], b: list[int]) -> list[int]` multiplying two polynomials where index i is coefficient of x^i. Strip trailing zeros (keep [0] if zero polynomial).",
        _make_harness([
            "poly_mul([1, 2], [3, 4]) == [3, 10, 8]",
            "poly_mul([1, -1], [1, 1]) == [1, 0, -1]",
            "poly_mul([0], [5, 6]) == [0]",
            "poly_mul([2, 0, 1], [1, 1]) == [2, 2, 1, 1]",
        ]),
    ),
    CognitiveTask(
        "exp_sym_05", "explore", "symbolic", 3,
        "Write a Python function `is_satisfiable_2sat(n: int, clauses: list[tuple[int, int]]) -> bool` determining if a 2-SAT formula over variables 1..n (negative int means negation) is satisfiable.",
        _make_harness([
            "is_satisfiable_2sat(2, [(1, 2), (-1, 2), (1, -2)]) is True",
            "is_satisfiable_2sat(1, [(1, 1), (-1, -1)]) is False",
            "is_satisfiable_2sat(3, [(1, 2), (-2, 3), (-3, -1), (1, -3), (-1, -2), (2, 3)]) is False",
            "is_satisfiable_2sat(2, [(1, 2), (-1, 2), (1, -2), (-1, -2)]) is False",
        ]),
    ),
    CognitiveTask(
        "exp_sym_06", "explore", "symbolic", 2,
        "Write a Python function `mod_inverse(a: int, m: int) -> int` returning x in [0, m-1] such that (a * x) % m == 1, or -1 if no modular inverse exists (use Extended Euclidean algorithm; handle negative a).",
        _make_harness([
            "mod_inverse(3, 11) == 4",
            "mod_inverse(10, 17) == 12",
            "mod_inverse(6, 9) == -1",
            "mod_inverse(-3, 11) == 7",
        ]),
    ),

    # --- Axis 3: Autonomous Debugging & Patching ---
    CognitiveTask(
        "exp_dbg_01", "explore", "debugging", 1,
        "Fix the bug in this binary search function so `first_ge(arr: list[int], target: int) -> int` returns the smallest index i with arr[i] >= target, or len(arr) if none exists.\nBuggy code:\n```python\ndef first_ge(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] > target:\n            hi = mid - 1\n        else:\n            lo = mid + 1\n    return lo\n```",
        _make_harness([
            "first_ge([1, 2, 2, 2, 5], 2) == 1",
            "first_ge([1, 3, 5], 6) == 3",
            "first_ge([1, 3, 5], 0) == 0",
            "first_ge([], 1) == 0",
            "first_ge([2, 4, 6], 4) == 1",
        ]),
    ),
    CognitiveTask(
        "exp_dbg_02", "explore", "debugging", 2,
        "Fix the bugs in this LRU cache class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if missing) and `put(key: int, value: int) -> None`.\nBuggy code:\n```python\nclass LRUCache:\n    def __init__(self, capacity):\n        self.cap = capacity\n        self.data = {}\n    def get(self, key):\n        return self.data.get(key, -1)\n    def put(self, key, value):\n        if len(self.data) >= self.cap:\n            self.data.pop(next(iter(self.data)))\n        self.data[key] = value\n```",
        _make_harness([
            "(lambda c: (c.put(1,1), c.put(2,2), c.get(1), c.put(3,3), c.get(2), c.put(4,4), c.get(1), c.get(3), c.get(4))) (LRUCache(2)) == (None, None, 1, None, -1, None, -1, 3, 4)",
            "(lambda c: (c.put(1,10), c.put(1,20), c.put(2,30), c.get(1), c.get(2))) (LRUCache(2)) == (None, None, None, 20, 30)",
        ]),
    ),
    CognitiveTask(
        "exp_dbg_03", "explore", "debugging", 2,
        "Fix the bug in this matrix rotation function `rotate_90_cw(mat: list[list[int]]) -> list[list[int]]` that must return a NEW matrix rotated 90 degrees clockwise (supports non-square M x N matrices too!).\nBuggy code:\n```python\ndef rotate_90_cw(mat):\n    n = len(mat)\n    for i in range(n):\n        for j in range(n):\n            mat[j][n-1-i] = mat[i][j]\n    return mat\n```",
        _make_harness([
            "rotate_90_cw([[1,2],[3,4]]) == [[3,1],[4,2]]",
            "rotate_90_cw([[1,2,3],[4,5,6]]) == [[4,1],[5,2],[6,3]]",
            "rotate_90_cw([[7]]) == [[7]]",
            "rotate_90_cw([]) == []",
        ]),
    ),
    CognitiveTask(
        "exp_dbg_04", "explore", "debugging", 2,
        "Fix the subtle cycle/negative bug in `max_subarray_circular(nums: list[int]) -> int` returning the maximum possible sum of a non-empty subarray in a circular integer array (including all-negative arrays!).\nBuggy code:\n```python\ndef max_subarray_circular(nums):\n    cur = best = 0\n    for x in nums:\n        cur = max(0, cur + x)\n        best = max(best, cur)\n    return best\n```",
        _make_harness([
            "max_subarray_circular([1, -2, 3, -2]) == 3",
            "max_subarray_circular([5, -3, 5]) == 10",
            "max_subarray_circular([-3, -2, -5]) == -2",
            "max_subarray_circular([3, -1, 2, -1]) == 4",
        ]),
    ),
    CognitiveTask(
        "exp_dbg_05", "explore", "debugging", 2,
        "Fix the bug in `is_valid_bst(nodes: list[int | None]) -> bool` which checks if a level-order binary tree array (None for missing child, index i has children 2i+1 and 2i+2) is a strictly valid BST.\nBuggy code:\n```python\ndef is_valid_bst(nodes):\n    for i, v in enumerate(nodes):\n        if v is None: continue\n        l, r = 2*i+1, 2*i+2\n        if l < len(nodes) and nodes[l] is not None and nodes[l] >= v: return False\n        if r < len(nodes) and nodes[r] is not None and nodes[r] <= v: return False\n    return True\n```",
        _make_harness([
            "is_valid_bst([5, 3, 7, 2, 4, 6, 8]) is True",
            "is_valid_bst([5, 1, 7, None, None, 3, 8]) is False",
            "is_valid_bst([2, 2, 3]) is False",
            "is_valid_bst([]) is True",
        ]),
    ),
    CognitiveTask(
        "exp_dbg_06", "explore", "debugging", 3,
        "Fix the bug in `regex_match(s: str, p: str) -> bool` supporting '.' (any single char) and '*' (zero or more of preceding element), matching the ENTIRE string s.\nBuggy code:\n```python\ndef regex_match(s, p):\n    if not p: return not s\n    first = bool(s) and p[0] in {s[0], '.'}\n    if len(p) >= 2 and p[1] == '*':\n        return first and regex_match(s[1:], p)\n    return first and regex_match(s[1:], p[1:])\n```",
        _make_harness([
            "regex_match('aa', 'a*') is True",
            "regex_match('ab', '.*') is True",
            "regex_match('aab', 'c*a*b') is True",
            "regex_match('mississippi', 'mis*is*p*.') is False",
            "regex_match('aaaaaaaaaaaaab', 'a*a*a*a*a*a*a*a*a*a*c') is False",
        ]),
    ),

    # --- Axis 4: Compositional Multi-Step Synthesis ---
    CognitiveTask(
        "exp_cmp_01", "explore", "compositional", 2,
        "Write a Python function `prime_factor_lcm(nums: list[int]) -> int` that returns the LCM of positive integers in `nums` modulo 1000000007 (use exact prime factorization exponents before taking mod!).",
        _make_harness([
            "prime_factor_lcm([4, 6, 8]) == 24",
            "prime_factor_lcm([12, 18, 30]) == 180",
            "prime_factor_lcm([97, 101, 103, 107, 109]) == (97*101*103*107*109) % 1000000007",
            "prime_factor_lcm([1]) == 1",
        ]),
    ),
    CognitiveTask(
        "exp_cmp_02", "explore", "compositional", 2,
        "Write a Python function `schedule_max_weight(jobs: list[tuple[int, int, int]]) -> int` where each job is (start, end, profit). Return maximum total profit of non-overlapping jobs (touching endpoints allowed, i.e., end1 <= start2).",
        _make_harness([
            "schedule_max_weight([(1,3,50),(2,4,10),(3,5,40),(3,6,70)]) == 120",
            "schedule_max_weight([(1,2,20),(2,3,20),(3,4,20)]) == 60",
            "schedule_max_weight([(1,10,100),(2,3,40),(4,5,50)]) == 100",
            "schedule_max_weight([]) == 0",
        ]),
    ),
    CognitiveTask(
        "exp_cmp_03", "explore", "compositional", 2,
        "Write a Python function `count_components_after_removals(n: int, edges: list[tuple[int, int]], removed: list[int]) -> int` returning the number of connected components among remaining nodes after deleting all nodes in `removed` (nodes are 0..n-1).",
        _make_harness([
            "count_components_after_removals(5, [(0,1),(1,2),(2,3),(3,4)], [2]) == 2",
            "count_components_after_removals(4, [(0,1),(1,2),(2,3),(3,0)], [0]) == 1",
            "count_components_after_removals(3, [(0,1)], [0,1,2]) == 0",
            "count_components_after_removals(4, [], [1]) == 3",
        ]),
    ),
    CognitiveTask(
        "exp_cmp_04", "explore", "compositional", 3,
        "Write a Python function `matrix_pow_mod(mat: list[list[int]], exp: int, mod: int) -> list[list[int]]` computing mat^exp % mod for a square matrix in O(d^3 log exp) time.",
        _make_harness([
            "matrix_pow_mod([[1,1],[1,0]], 10, 1000000007)[0][1] == 55",
            "matrix_pow_mod([[1,1],[1,0]], 0, 1000) == [[1,0],[0,1]]",
            "matrix_pow_mod([[2,1],[0,2]], 5, 100) == [[32,80],[0,32]]",
        ]),
    ),
    CognitiveTask(
        "exp_cmp_05", "explore", "compositional", 3,
        "Write a Python function `min_window_substring(s: str, t: str) -> str` returning the shortest substring of s containing all characters of t (with multiplicities), or '' if none exists, in O(|s|+|t|) time.",
        _make_harness([
            "min_window_substring('ADOBECODEBANC', 'ABC') == 'BANC'",
            "min_window_substring('a', 'a') == 'a'",
            "min_window_substring('a', 'aa') == ''",
            "min_window_substring('abacaba', 'aab') == 'aba'",
        ]),
    ),
    CognitiveTask(
        "exp_cmp_06", "explore", "compositional", 3,
        "Write a Python function `huffman_cost(freqs: list[int]) -> int` returning the minimum total weighted path length (sum of internal merge costs) to build a Huffman tree over positive frequencies `freqs`. If len <= 1, return 0.",
        _make_harness([
            "huffman_cost([5, 9, 12, 13, 16, 45]) == 224",
            "huffman_cost([1, 2, 3]) == 9",
            "huffman_cost([10]) == 0",
            "huffman_cost([]) == 0",
        ]),
    ),

    # --- Axis 5: OOD Depth, Constraints & Multi-Step Reasoning ---
    CognitiveTask(
        "exp_ood_01", "explore", "ood_reasoning", 2,
        "Write a Python function `solve_n_queens_count(n: int) -> int` returning the number of distinct valid placements of n queens on an n x n chessboard.",
        _make_harness([
            "solve_n_queens_count(1) == 1",
            "solve_n_queens_count(4) == 2",
            "solve_n_queens_count(8) == 92",
            "solve_n_queens_count(3) == 0",
        ]),
    ),
    CognitiveTask(
        "exp_ood_02", "explore", "ood_reasoning", 2,
        "Write a Python function `min_jumps_grid(grid: list[list[int]]) -> int` returning the shortest BFS path length (number of steps, 4-directional) from (0,0) to (R-1,C-1) where 0 is open and 1 is blocked, with permission to break AT MOST ONE wall (1). Return -1 if impossible.",
        _make_harness([
            "min_jumps_grid([[0,1,0],[0,1,0],[0,1,0]]) == 4",
            "min_jumps_grid([[0,1,1],[1,1,1],[1,1,0]]) == -1",
            "min_jumps_grid([[0,0],[0,0]]) == 2",
            "min_jumps_grid([[0]]) == 0",
        ]),
    ),
    CognitiveTask(
        "exp_ood_03", "explore", "ood_reasoning", 3,
        "Write a Python function `can_partition_k_subsets(nums: list[int], k: int) -> bool` returning True iff `nums` (positive ints) can be partitioned into k non-empty subsets of equal sum.",
        _make_harness([
            "can_partition_k_subsets([4,3,2,3,5,2,1], 4) is True",
            "can_partition_k_subsets([1,2,3,4], 3) is False",
            "can_partition_k_subsets([2,2,2,2,3,4,5], 4) is False",
            "can_partition_k_subsets([5,5,5,5], 4) is True",
        ]),
    ),
    CognitiveTask(
        "exp_ood_04", "explore", "ood_reasoning", 3,
        "Write a Python function `crt_solve(remainders: list[int], moduli: list[int]) -> tuple[int, int]` solving the system x == r_i (mod m_i) for arbitrary positive moduli (not necessarily coprime!). Return (x_min, lcm_m) with 0 <= x_min < lcm_m, or (-1, -1) if no solution.",
        _make_harness([
            "crt_solve([2, 3, 2], [3, 5, 7]) == (23, 105)",
            "crt_solve([1, 3], [4, 6]) == (9, 12)",
            "crt_solve([1, 2], [4, 6]) == (-1, -1)",
            "crt_solve([0, 0], [6, 10]) == (0, 30)",
        ]),
    ),
    CognitiveTask(
        "exp_ood_05", "explore", "ood_reasoning", 3,
        "Write a Python function `water_jug_min_steps(a: int, b: int, target: int) -> int` returning the minimum number of actions (fill A, fill B, empty A, empty B, pour A->B, pour B->A) to measure exact `target` liters in either jug, or -1 if impossible.",
        _make_harness([
            "water_jug_min_steps(3, 5, 4) == 6",
            "water_jug_min_steps(2, 6, 5) == -1",
            "water_jug_min_steps(4, 3, 0) == 0",
            "water_jug_min_steps(5, 7, 2) == 2",
        ]),
    ),
    CognitiveTask(
        "exp_ood_06", "explore", "ood_reasoning", 3,
        "Write a Python function `knapsack_01_items(weights: list[int], values: list[int], cap: int) -> tuple[int, list[int]]` returning (max_value, sorted_indices_of_chosen_items) for 0/1 knapsack.",
        _make_harness([
            "(lambda r: r[0] == 9 and sum(w for i,w in enumerate([2,3,4,5]) if i in r[1]) <= 5 and sum(v for i,v in enumerate([3,4,5,6]) if i in r[1]) == 9)(knapsack_01_items([2,3,4,5],[3,4,5,6],5))",
            "knapsack_01_items([10],[100],5) == (0, [])",
            "(lambda r: r[0] == 220 and sum(w for i,w in enumerate([10,20,30]) if i in r[1]) <= 50 and sum(v for i,v in enumerate([60,100,120]) if i in r[1]) == 220)(knapsack_01_items([10,20,30],[60,100,120],50))",
        ]),
    ),
]


# ==============================================================================
# 2. IMMUTABLE HELD-OUT GENERALIZATION TEST SUITE (20 Strictly Unseen Tasks!)
# ==============================================================================
HELDOUT_TASKS: List[CognitiveTask] = [
    # --- Heldout Axis 1: Algorithmic ---
    CognitiveTask(
        "ho_alg_01", "heldout", "algorithmic", 2,
        "Write a Python function `bellman_ford_or_neg_cycle(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int | str` for a directed graph with possibly negative edge weights (u, v, w). Return shortest distance from src to dst, 'NEG_CYCLE' if a negative cycle is reachable from src that can reach dst (or any reachable neg cycle), or 'UNREACHABLE' if dst cannot be reached.",
        _make_harness([
            "bellman_ford_or_neg_cycle(4, [(0,1,4),(0,2,5),(2,1,-3),(1,3,2)], 0, 3) == 4",
            "bellman_ford_or_neg_cycle(3, [(0,1,1),(1,2,-2),(2,1,-2)], 0, 2) == 'NEG_CYCLE'",
            "bellman_ford_or_neg_cycle(3, [(0,1,2)], 0, 2) == 'UNREACHABLE'",
            "bellman_ford_or_neg_cycle(2, [(0,1,-5)], 0, 1) == -5",
        ]),
    ),
    CognitiveTask(
        "ho_alg_02", "heldout", "algorithmic", 2,
        "Write a Python function `min_meeting_rooms(intervals: list[list[int]]) -> int` returning the minimum number of rooms required so all meetings [start, end) (half-open: end == next start does NOT overlap) can happen.",
        _make_harness([
            "min_meeting_rooms([[0,30],[5,10],[15,20]]) == 2",
            "min_meeting_rooms([[7,10],[2,4]]) == 1",
            "min_meeting_rooms([[1,5],[5,10],[10,15]]) == 1",
            "min_meeting_rooms([]) == 0",
            "min_meeting_rooms([[1,10],[2,7],[3,19],[8,12],[10,20],[11,30]]) == 4",
        ]),
    ),
    CognitiveTask(
        "ho_alg_03", "heldout", "algorithmic", 2,
        "Write a Python function `longest_palindromic_subseq_len(s: str) -> int` returning the length of the longest palindromic subsequence (not necessarily contiguous) in string s.",
        _make_harness([
            "longest_palindromic_subseq_len('bbbab') == 4",
            "longest_palindromic_subseq_len('cbbd') == 2",
            "longest_palindromic_subseq_len('a') == 1",
            "longest_palindromic_subseq_len('abcdef') == 1",
            "longest_palindromic_subseq_len('agbdba') == 5",
        ]),
    ),
    CognitiveTask(
        "ho_alg_04", "heldout", "algorithmic", 3,
        "Write a Python function `mst_kruskal_weight(n: int, edges: list[tuple[int, int, int]]) -> int` returning the total weight of a Minimum Spanning Tree of an undirected weighted graph on nodes 0..n-1, or -1 if disconnected.",
        _make_harness([
            "mst_kruskal_weight(4, [(0,1,10),(0,2,6),(0,3,5),(1,3,15),(2,3,4)]) == 19",
            "mst_kruskal_weight(3, [(0,1,2)]) == -1",
            "mst_kruskal_weight(1, []) == 0",
            "mst_kruskal_weight(4, [(0,1,1),(1,2,2),(2,3,3),(3,0,4),(0,2,5)]) == 6",
        ]),
    ),

    # --- Heldout Axis 2: Symbolic ---
    CognitiveTask(
        "ho_sym_01", "heldout", "symbolic", 2,
        "Write a Python function `eval_boolean_expr(expr: str, env: dict[str, bool]) -> bool` supporting variable names, 'NOT', 'AND', 'OR', and parentheses '(', ')' with standard precedence (NOT > AND > OR; do NOT use eval/exec).",
        _make_harness([
            "eval_boolean_expr('a AND NOT b OR c', {'a': True, 'b': True, 'c': True}) is True",
            "eval_boolean_expr('a AND NOT (b OR c)', {'a': True, 'b': False, 'c': True}) is False",
            "eval_boolean_expr('NOT NOT a AND b', {'a': True, 'b': True}) is True",
            "eval_boolean_expr('(a OR b) AND (NOT a OR c)', {'a': True, 'b': False, 'c': False}) is False",
        ]),
    ),
    CognitiveTask(
        "ho_sym_02", "heldout", "symbolic", 2,
        "Write a Python function `decode_nested_string(s: str) -> str` decoding strings like '3[a2[c]]' -> 'accaccacc' with arbitrary nesting and multi-digit counts.",
        _make_harness([
            "decode_nested_string('3[a]2[bc]') == 'aaabcbc'",
            "decode_nested_string('3[a2[c]]') == 'accaccacc'",
            "decode_nested_string('2[abc]3[cd]ef') == 'abcabccdcdcdef'",
            "decode_nested_string('10[a]') == 'aaaaaaaaaa'",
        ]),
    ),
    CognitiveTask(
        "ho_sym_03", "heldout", "symbolic", 3,
        "Write a Python function `run_stack_machine(ops: list[str]) -> list[int]` supporting 'PUSH n', 'POP', 'DUP', 'SWAP', 'ADD', 'MUL', 'SUB' (pops top b then a, pushes a - b), 'JZ label' (pops top, if 0 jumps to 'LABEL name'), 'JMP label', and 'LABEL name'. Return final stack bottom-to-top.",
        _make_harness([
            "run_stack_machine(['PUSH 5', 'PUSH 3', 'SUB', 'PUSH 4', 'MUL']) == [8]",
            "run_stack_machine(['PUSH 4', 'DUP', 'MUL', 'PUSH 2', 'SWAP', 'SUB']) == [-14]",
            "run_stack_machine(['PUSH 0', 'JZ skip', 'PUSH 1', 'LABEL skip', 'PUSH 7']) == [7]",
            "run_stack_machine(['PUSH 3', 'PUSH 1', 'ADD', 'DUP', 'MUL']) == [16]",
        ]),
    ),
    CognitiveTask(
        "ho_sym_04", "heldout", "symbolic", 3,
        "Write a Python function `simplify_unix_path(path: str) -> str` canonicalizing a Unix path (handling multiple '/', '.', '..', and root clamping).",
        _make_harness([
            "simplify_unix_path('/home//foo/') == '/home/foo'",
            "simplify_unix_path('/a/./b/../../c/') == '/c'",
            "simplify_unix_path('/../') == '/'",
            "simplify_unix_path('/a//b////c/d//././/..') == '/a/b/c'",
        ]),
    ),

    # --- Heldout Axis 3: Debugging ---
    CognitiveTask(
        "ho_dbg_01", "heldout", "debugging", 2,
        "Fix the bug in `quicksort_3way(arr: list[int]) -> list[int]` which must return a new sorted list cleanly handling massive duplicate elements in O(n log n) without RecursionError.\nBuggy code:\n```python\ndef quicksort_3way(arr):\n    if len(arr) <= 1: return arr\n    p = arr[0]\n    left = [x for x in arr[1:] if x <= p]\n    right = [x for x in arr[1:] if x > p]\n    return quicksort_3way(left) + [p] + quicksort_3way(right)\n```",
        _make_harness([
            "quicksort_3way([3,1,4,1,5,9,2,6,5]) == [1,1,2,3,4,5,5,6,9]",
            "quicksort_3way([7]*5000) == [7]*5000",
            "quicksort_3way([]) == []",
            "quicksort_3way([5,4,3,2,1]) == [1,2,3,4,5]",
        ]),
    ),
    CognitiveTask(
        "ho_dbg_02", "heldout", "debugging", 2,
        "Fix the bug in `find_all_anagrams(s: str, p: str) -> list[int]` returning all starting indices of p's anagrams in s in O(|s|) time.\nBuggy code:\n```python\ndef find_all_anagrams(s, p):\n    res = []\n    for i in range(len(s) - len(p)):\n        if set(s[i:i+len(p)]) == set(p):\n            res.append(i)\n    return res\n```",
        _make_harness([
            "find_all_anagrams('cbaebabacd', 'abc') == [0, 6]",
            "find_all_anagrams('abab', 'ab') == [0, 1, 2]",
            "find_all_anagrams('baa', 'aa') == [1]",
            "find_all_anagrams('a', 'ab') == []",
        ]),
    ),
    CognitiveTask(
        "ho_dbg_03", "heldout", "debugging", 2,
        "Fix the bug in `has_directed_cycle(n: int, edges: list[tuple[int, int]]) -> bool` checking whether a directed graph on 0..n-1 contains a cycle.\nBuggy code:\n```python\ndef has_directed_cycle(n, edges):\n    g = [[] for _ in range(n)]\n    for u, v in edges: g[u].append(v)\n    seen = set()\n    def dfs(u):\n        seen.add(u)\n        for v in g[u]:\n            if v in seen or dfs(v): return True\n        return False\n    return any(dfs(i) for i in range(n) if i not in seen)\n```",
        _make_harness([
            "has_directed_cycle(4, [(0,1),(0,2),(1,3),(2,3)]) is False",
            "has_directed_cycle(3, [(0,1),(1,2),(2,0)]) is True",
            "has_directed_cycle(2, [(0,0)]) is True",
            "has_directed_cycle(4, [(0,1),(2,3)]) is False",
        ]),
    ),
    CognitiveTask(
        "ho_dbg_04", "heldout", "debugging", 3,
        "Fix the bug in `count_inversions(arr: list[int]) -> int` returning the number of pairs (i, j) with i < j and arr[i] > arr[j] in O(n log n) time.\nBuggy code:\n```python\ndef count_inversions(arr):\n    cnt = 0\n    for i in range(len(arr) - 1):\n        if arr[i] > arr[i+1]: cnt += 1\n    return cnt\n```",
        _make_harness([
            "count_inversions([2, 4, 1, 3, 5]) == 3",
            "count_inversions([5, 4, 3, 2, 1]) == 10",
            "count_inversions([1, 2, 3, 4]) == 0",
            "count_inversions(list(range(500, 0, -1))) == 500 * 499 // 2",
        ]),
    ),

    # --- Heldout Axis 4: Compositional Hybrids ---
    CognitiveTask(
        "ho_cmp_01", "heldout", "compositional", 3,
        "Write a Python function `nth_tribonacci_mod(n: int, mod: int) -> int` where T(0)=0, T(1)=1, T(2)=1, T(k)=T(k-1)+T(k-2)+T(k-3), working for n up to 10^18 in O(log n) time using matrix exponentiation.",
        _make_harness([
            "nth_tribonacci_mod(4, 1000000007) == 4",
            "nth_tribonacci_mod(25, 1000000007) == 1389537",
            "nth_tribonacci_mod(0, 1000) == 0",
            "nth_tribonacci_mod(1000000000000, 1000000007) == 115825483",
        ]),
    ),
    CognitiveTask(
        "ho_cmp_02", "heldout", "compositional", 3,
        "Write a Python function `shortest_path_with_k_discounts(n: int, edges: list[tuple[int, int, int]], src: int, dst: int, k: int) -> int` for an undirected graph (u, v, w) where you can halve (w // 2) at most k edge weights along the path. Return min cost or -1.",
        _make_harness([
            "shortest_path_with_k_discounts(5, [(0,1,4),(2,1,3),(1,4,11),(3,2,3),(3,4,2)], 0, 4, 1) == 9",
            "shortest_path_with_k_discounts(4, [(0,1,10),(1,2,10),(2,3,10)], 0, 3, 2) == 20",
            "shortest_path_with_k_discounts(3, [(0,1,5)], 0, 2, 1) == -1",
            "shortest_path_with_k_discounts(2, [(0,1,7)], 0, 1, 1) == 3",
        ]),
    ),
    CognitiveTask(
        "ho_cmp_03", "heldout", "compositional", 3,
        "Write a Python function `max_rectangle_histogram(heights: list[int]) -> int` returning the area of the largest rectangle in a histogram in O(n) time.",
        _make_harness([
            "max_rectangle_histogram([2,1,5,6,2,3]) == 10",
            "max_rectangle_histogram([2,4]) == 4",
            "max_rectangle_histogram([]) == 0",
            "max_rectangle_histogram([6,2,5,4,5,1,6]) == 12",
        ]),
    ),
    CognitiveTask(
        "ho_cmp_04", "heldout", "compositional", 3,
        "Write a Python function `count_ways_coin_change(coins: list[int], amount: int) -> int` returning the number of distinct combinations (order does NOT matter) of coins summing to `amount`.",
        _make_harness([
            "count_ways_coin_change([1,2,5], 5) == 4",
            "count_ways_coin_change([2], 3) == 0",
            "count_ways_coin_change([10], 10) == 1",
            "count_ways_coin_change([1,2,5], 0) == 1",
        ]),
    ),

    # --- Heldout Axis 5: OOD Depth & Constraints ---
    CognitiveTask(
        "ho_ood_01", "heldout", "ood_reasoning", 3,
        "Write a Python function `solve_sudoku_4x4(board: list[list[int]]) -> list[list[int]]` solving a 4x4 Sudoku (2x2 boxes, digits 1..4, 0 = empty) and returning the completed 4x4 grid.",
        _make_harness([
            "(lambda s: all(set(r)=={1,2,3,4} for r in s) and all(set(s[r][c] for r in range(4))=={1,2,3,4} for c in range(4)) and all(set(s[r+dr][c+dc] for dr in range(2) for dc in range(2))=={1,2,3,4} for r in (0,2) for c in (0,2)) and s[0][0]==1 and s[1][2]==2 and s[2][1]==3 and s[3][3]==4)(solve_sudoku_4x4([[1,0,0,0],[0,0,2,0],[0,3,0,0],[0,0,0,4]]))",
            "(lambda s: all(set(r)=={1,2,3,4} for r in s) and all(set(s[r][c] for r in range(4))=={1,2,3,4} for c in range(4)) and all(set(s[r+dr][c+dc] for dr in range(2) for dc in range(2))=={1,2,3,4} for r in (0,2) for c in (0,2)) and s[0][1]==2 and s[1][3]==3 and s[2][3]==1 and s[3][0]==3 and s[3][2]==4)(solve_sudoku_4x4([[0,2,0,0],[0,0,0,3],[0,0,0,1],[3,0,4,0]]))",
        ]),
    ),
    CognitiveTask(
        "ho_ood_02", "heldout", "ood_reasoning", 3,
        "Write a Python function `word_ladder_length(begin: str, end: str, word_list: list[str]) -> int` returning the number of words in the shortest transformation sequence from `begin` to `end` changing 1 letter at a time using words in `word_list` (or 0 if impossible).",
        _make_harness([
            "word_ladder_length('hit', 'cog', ['hot','dot','dog','lot','log','cog']) == 5",
            "word_ladder_length('hit', 'cog', ['hot','dot','dog','lot','log']) == 0",
            "word_ladder_length('a', 'c', ['a','b','c']) == 2",
        ]),
    ),
    CognitiveTask(
        "ho_ood_03", "heldout", "ood_reasoning", 3,
        "Write a Python function `stone_game_max_diff(piles: list[int]) -> int`: two optimal players take turns picking either the first or last pile from `piles`. Return (first_player_score - second_player_score) under optimal play.",
        _make_harness([
            "stone_game_max_diff([5, 3, 4, 5]) == 1",
            "stone_game_max_diff([1, 5, 2]) == -2",
            "stone_game_max_diff([1, 5, 233, 7]) == 222",
            "stone_game_max_diff([10]) == 10",
        ]),
    ),
    CognitiveTask(
        "ho_ood_04", "heldout", "ood_reasoning", 3,
        "Write a Python function `min_cuts_palindrome(s: str) -> int` returning the minimum number of cuts needed to partition string s into palindromic substrings.",
        _make_harness([
            "min_cuts_palindrome('aab') == 1",
            "min_cuts_palindrome('a') == 0",
            "min_cuts_palindrome('ab') == 1",
            "min_cuts_palindrome('abacdcaba') == 0",
            "min_cuts_palindrome('banana') == 1",
        ]),
    ),
]


# ==============================================================================
# 3. IMMUTABLE ANTI-FORGETTING ANCHOR SUITE (6 Core Retention Tasks)
# ==============================================================================
ANCHOR_TASKS: List[CognitiveTask] = [
    CognitiveTask(
        "anc_01", "anchor", "anchor", 1,
        "Write a Python function `is_prime(n: int) -> bool` returning True iff integer n is prime.",
        _make_harness([
            "is_prime(2) is True", "is_prime(1) is False", "is_prime(0) is False",
            "is_prime(-7) is False", "is_prime(97) is True", "is_prime(100) is False",
        ]),
    ),
    CognitiveTask(
        "anc_02", "anchor", "anchor", 1,
        "Write a Python function `gcd_list(nums: list[int]) -> int` returning the greatest common divisor of a non-empty list of positive integers.",
        _make_harness([
            "gcd_list([12, 18, 24]) == 6", "gcd_list([7, 13]) == 1", "gcd_list([42]) == 42",
        ]),
    ),
    CognitiveTask(
        "anc_03", "anchor", "anchor", 1,
        "Write a Python function `balanced_brackets(s: str) -> bool` checking whether (), [], {} in string s (ignoring other chars) are properly balanced.",
        _make_harness([
            "balanced_brackets('([{}])') is True", "balanced_brackets('([)]') is False",
            "balanced_brackets('a+(b*[c-d])') is True", "balanced_brackets('(((') is False",
        ]),
    ),
    CognitiveTask(
        "anc_04", "anchor", "anchor", 1,
        "Write a Python function `flatten_nested(xs)` recursively flattening nested Python lists of arbitrary depth into a single flat list.",
        _make_harness([
            "flatten_nested([1, [2, [3, 4], 5], []]) == [1, 2, 3, 4, 5]",
            "flatten_nested([]) == []",
            "flatten_nested([[[7]]]) == [7]",
        ]),
    ),
    CognitiveTask(
        "anc_05", "anchor", "anchor", 1,
        "Write a Python function `two_sum_indices(nums: list[int], target: int) -> tuple[int, int]` returning (i, j) with i < j and nums[i] + nums[j] == target, or (-1, -1) if none.",
        _make_harness([
            "two_sum_indices([2, 7, 11, 15], 9) == (0, 1)",
            "two_sum_indices([3, 3], 6) == (0, 1)",
            "two_sum_indices([1, 2, 3], 10) == (-1, -1)",
        ]),
    ),
    CognitiveTask(
        "anc_06", "anchor", "anchor", 1,
        "Write a Python function `run_length_encode(s: str) -> list[tuple[str, int]]` encoding consecutive identical chars into (char, count) pairs.",
        _make_harness([
            "run_length_encode('aaabbc') == [('a',3),('b',2),('c',1)]",
            "run_length_encode('') == []",
            "run_length_encode('x') == [('x',1)]",
        ]),
    ),
]
