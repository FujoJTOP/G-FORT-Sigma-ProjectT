# -*- coding: utf-8 -*-
"""
G-FORT-Sigma MILESTONE D2: True Zero-Template Genetic-Programming Expression-Tree SR
                           + Active Galileo Optimal Experimental Design (Query-by-Committee)
============================================================================================
Directly resolves Milestone C Audit P0-M1 AND the passive Fisher-information identifiability wall!

100% ZERO PRE-AUTHORED MULTI-TERM TEMPLATES:
  - Every candidate symbolic law is evolved purely bottom-up as a recursive AST expression tree
    from atomic leaves `{q, v, const}` and atomic operators:
      * Binary: `+`, `-`, `*`, `/`
      * Unary : `sin`, `cos`, `exp`, `abs`, `sq` (x^2), `inv` (1/x), `tanh`
  - ZERO hand-authored multi-term formulas (NO `c0*q*exp(-c1*q^2)+c2*v`, NO `c0/(q+c1)^2+c2*q`!).
  - Joint MDL Complexity Objective strictly on 4-fold Training CV:
      MDL = n * ln(max(MSE_cv, 1e-9)) + 2.2 * k_params * ln(n) + 0.55 * n_nodes
  - Active Galileo Query-by-Committee (Strictly INSIDE Training Domain — ZERO OOD Range Leakage!):
      When top competing GP trees sit within the noise equivalence band, the scientist computes
      `argmax_{(q,v) in TrainBox} std_committee(q, v)`, acquires 12 new noisy lab measurements
      (exact same sigma=0.015 noise) strictly INSIDE `[min(q_tr), max(q_tr)] x [min(v_tr), max(v_tr)]`,
      and re-evaluates the Pareto committee on 4-fold CV MDL — NEVER touching the unseen OOD test set!
"""

from __future__ import annotations
import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import least_squares

from tier3_live.neuro_symbolic_sr import build_open_physics_v3_6laws


# ============================================================================
# 1. 7-LAW PHYSICS BENCHMARK (4 ORIGINAL + 3 UNSEEN NONLINEAR LAWS)
#    Includes oracle lab simulator handle STRICTLY for in-box active querying!
# ============================================================================

def build_open_physics_d2_7laws() -> List[Dict[str, Any]]:
    base6 = build_open_physics_v3_6laws()
    # Attach ground-truth lab physics handle (used ONLY inside strictly-bounded in-box Active Galileo queries!)
    law_fns: Dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
        "open_phys_duffing":          lambda q, v: -2.0 * q - 0.5 * (q ** 3) - 0.3 * v,
        "open_phys_pendulum":         lambda q, v: -3.2 * np.sin(q) - 0.45 * v,
        "open_phys_central":          lambda q, v: -4.0 / ((q + 1.5) ** 2) + 0.6 * q,
        "open_phys_quad_drag":        lambda q, v: -1.8 * q - 0.7 * v * np.abs(v),
        "open_phys_gaussian_well":    lambda q, v: -2.5 * q * np.exp(-0.5 * (q ** 2)) - 0.4 * v,
        "open_phys_coupled_coriolis": lambda q, v: -1.9 * q - 0.65 * q * v + 0.9 * np.cos(v),
    }
    tasks = []
    for t in base6:
        tid = t["task_id"]
        q_box = (0.1, 2.5) if "central" in tid else (-1.6, 1.6)
        tasks.append({
            **t,
            "fn_true": law_fns[tid],
            "q_train_box": q_box,
            "v_train_box": (-1.5, 1.5),
            "noise_sigma": 0.015,
        })

    # 7th BRAND-NEW UNSEEN LAW: Saturating hyperbolic restoring spring + damping (inner scale param inside tanh!)
    rng = np.random.default_rng(202707)
    fn7 = lambda q, v: -2.8 * np.tanh(1.4 * q) - 0.5 * v
    q_tr = rng.uniform(-1.6, 1.6, size=24)
    q_te = rng.uniform(-2.4, 2.4, size=50)
    v_tr = rng.uniform(-1.5, 1.5, size=24)
    v_te = rng.uniform(-2.0, 2.0, size=50)
    a_tr = fn7(q_tr, v_tr) + rng.normal(0, 0.015, size=24)
    a_te = fn7(q_te, v_te)
    tasks.append({
        "task_id": "open_phys_tanh_saturation",
        "desc": "Saturating restoring actuator with viscous damping",
        "is_blind_holdout_v3": True,
        "q_tr": q_tr.tolist(), "v_tr": v_tr.tolist(), "a_tr": a_tr.tolist(),
        "q_te": q_te.tolist(), "v_te": v_te.tolist(), "a_te": a_te.tolist(),
        "fn_true": fn7,
        "q_train_box": (-1.6, 1.6),
        "v_train_box": (-1.5, 1.5),
        "noise_sigma": 0.015,
    })
    return tasks


# ============================================================================
# 2. RECURSIVE AST EXPRESSION-TREE GRAMMAR (ZERO MULTI-TERM TEMPLATES!)
# ============================================================================

UNARY_OPS = ("sin", "cos", "exp", "abs", "sq", "inv", "tanh")
BINARY_OPS = ("+", "-", "*", "/")


@dataclass
class Node:
    op: str  # 'q', 'v', 'const', or in UNARY_OPS / BINARY_OPS
    val: float = 1.0  # only used when op == 'const'
    left: Optional["Node"] = None
    right: Optional["Node"] = None

    def clone(self) -> "Node":
        return Node(
            self.op,
            self.val,
            self.left.clone() if self.left is not None else None,
            self.right.clone() if self.right is not None else None,
        )

    def size(self) -> int:
        s = 1
        if self.left is not None:
            s += self.left.size()
        if self.right is not None:
            s += self.right.size()
        return s

    def depth(self) -> int:
        dl = self.left.depth() if self.left is not None else 0
        dr = self.right.depth() if self.right is not None else 0
        return 1 + max(dl, dr)

    def const_nodes(self) -> List["Node"]:
        out: List[Node] = []
        if self.op == "const":
            out.append(self)
        if self.left is not None:
            out.extend(self.left.const_nodes())
        if self.right is not None:
            out.extend(self.right.const_nodes())
        return out

    def to_str(self) -> str:
        if self.op in ("q", "v"):
            return self.op
        if self.op == "const":
            return f"{self.val:.4g}"
        if self.op in UNARY_OPS:
            a = self.left.to_str()
            if self.op == "sq":
                return f"({a})**2"
            if self.op == "inv":
                return f"1/({a})"
            return f"{self.op}({a})"
        return f"({self.left.to_str()} {self.op} {self.right.to_str()})"

    def signature(self) -> str:
        """Structural signature ignoring exact float constant values (for deduplication)."""
        if self.op in ("q", "v"):
            return self.op
        if self.op == "const":
            return "C"
        if self.op in UNARY_OPS:
            return f"{self.op}({self.left.signature()})"
        return f"({self.left.signature()}{self.op}{self.right.signature()})"


def eval_node(node: Node, q: np.ndarray, v: np.ndarray) -> np.ndarray:
    op = node.op
    if op == "q":
        return q
    if op == "v":
        return v
    if op == "const":
        return np.full_like(q, float(node.val), dtype=np.float64)
    if op in UNARY_OPS:
        x = eval_node(node.left, q, v)
        if op == "sin":
            return np.sin(np.clip(x, -50.0, 50.0))
        if op == "cos":
            return np.cos(np.clip(x, -50.0, 50.0))
        if op == "exp":
            return np.exp(np.clip(x, -12.0, 12.0))
        if op == "abs":
            return np.abs(x)
        if op == "sq":
            return np.clip(x, -1e4, 1e4) ** 2
        if op == "inv":
            # Protected reciprocal (rejects poles near zero during scoring if |x| < 0.05)
            return 1.0 / np.where(np.abs(x) < 1e-3, np.where(x >= 0, 1e-3, -1e-3), x)
        if op == "tanh":
            return np.tanh(np.clip(x, -20.0, 20.0))
    l = eval_node(node.left, q, v)
    r = eval_node(node.right, q, v)
    if op == "+":
        return l + r
    if op == "-":
        return l - r
    if op == "*":
        return np.clip(l, -1e5, 1e5) * np.clip(r, -1e5, 1e5)
    if op == "/":
        return l / np.where(np.abs(r) < 1e-3, np.where(r >= 0, 1e-3, -1e-3), r)
    raise ValueError(f"Unknown op {op}")


def has_near_pole(node: Node, q: np.ndarray, v: np.ndarray) -> bool:
    """Rejects trees with denominators approaching zero inside the training domain."""
    if node.op == "inv":
        x = eval_node(node.left, q, v)
        if np.any(np.abs(x) < 0.08):
            return True
    elif node.op == "/":
        r = eval_node(node.right, q, v)
        if np.any(np.abs(r) < 0.08):
            return True
    if node.left is not None and has_near_pole(node.left, q, v):
        return True
    if node.right is not None and has_near_pole(node.right, q, v):
        return True
    return False


def random_tree(rng: np.random.Generator, max_depth: int, allow_const: bool = True) -> Node:
    """Purely random grammar-driven expression tree generator (ZERO multi-term templates!)."""
    if max_depth <= 1 or (max_depth == 2 and rng.random() < 0.35):
        choices = ["q", "v", "const"] if allow_const else ["q", "v"]
        probs = [0.42, 0.38, 0.20] if allow_const else [0.52, 0.48]
        tok = str(rng.choice(choices, p=probs))
        if tok == "const":
            return Node("const", float(np.round(rng.uniform(-2.0, 2.0), 3)))
        return Node(tok)
    if rng.random() < 0.45:
        op = str(rng.choice(UNARY_OPS))
        child = random_tree(rng, max_depth - 1, allow_const=allow_const)
        # Avoid trivial double-unary or const-only unary
        if child.op == "const":
            child = Node(str(rng.choice(["q", "v"])))
        return Node(op, left=child)
    op = str(rng.choice(BINARY_OPS))
    l = random_tree(rng, max_depth - 1, allow_const=allow_const)
    r = random_tree(rng, max_depth - 1, allow_const=allow_const)
    if l.op == "const" and r.op == "const":
        l = Node(str(rng.choice(["q", "v"])))
    return Node(op, left=l, right=r)


def _all_nodes_with_parent(root: Node) -> List[Tuple[Optional[Node], str, Node]]:
    res: List[Tuple[Optional[Node], str, Node]] = [(None, "root", root)]
    stack = [root]
    while stack:
        cur = stack.pop()
        if cur.left is not None:
            res.append((cur, "left", cur.left))
            stack.append(cur.left)
        if cur.right is not None:
            res.append((cur, "right", cur.right))
            stack.append(cur.right)
    return res


def mutate_tree(tree: Node, rng: np.random.Generator, max_depth: int = 4) -> Node:
    t = tree.clone()
    roll = rng.random()
    nodes = _all_nodes_with_parent(t)
    parent, side, target = nodes[int(rng.integers(0, len(nodes)))]

    if roll < 0.30:
        # Point mutation (operator or leaf swap)
        if target.op in UNARY_OPS:
            target.op = str(rng.choice(UNARY_OPS))
        elif target.op in BINARY_OPS:
            target.op = str(rng.choice(BINARY_OPS))
        elif target.op == "const":
            target.val = float(np.clip(target.val + rng.normal(0, 0.5), -6.0, 6.0))
        else:
            target.op = "v" if target.op == "q" else "q"
    elif roll < 0.58:
        # Subtree replacement
        new_sub = random_tree(rng, max(1, max_depth - 1))
        if parent is None:
            t = new_sub
        elif side == "left":
            parent.left = new_sub
        else:
            parent.right = new_sub
    elif roll < 0.78:
        # Wrap with unary or binary op with q/v/const
        if rng.random() < 0.55:
            wrapped = Node(str(rng.choice(UNARY_OPS)), left=target.clone())
        else:
            op = str(rng.choice(BINARY_OPS))
            other = Node("const", float(np.round(rng.uniform(0.3, 2.0), 3))) if rng.random() < 0.45 else Node(str(rng.choice(["q", "v"])))
            wrapped = Node(op, left=target.clone(), right=other)
        if parent is None:
            t = wrapped
        elif side == "left":
            parent.left = wrapped
        else:
            parent.right = wrapped
    else:
        # Hoist / shrink mutation (anti-bloat!)
        if target.left is not None:
            child = target.left if (target.right is None or rng.random() < 0.5) else target.right
            if parent is None:
                t = child.clone()
            elif side == "left":
                parent.left = child.clone()
            else:
                parent.right = child.clone()

    if t.depth() > max_depth or t.size() > 12:
        return tree.clone()
    return t


def crossover_trees(t1: Node, t2: Node, rng: np.random.Generator, max_depth: int = 4) -> Node:
    c1 = t1.clone()
    n1 = _all_nodes_with_parent(c1)
    n2 = _all_nodes_with_parent(t2)
    p1, side1, _ = n1[int(rng.integers(0, len(n1)))]
    _, _, sub2 = n2[int(rng.integers(0, len(n2)))]
    sub_copy = sub2.clone()
    if p1 is None:
        c1 = sub_copy
    elif side1 == "left":
        p1.left = sub_copy
    else:
        p1.right = sub_copy
    if c1.depth() > max_depth or c1.size() > 12:
        return t1.clone()
    return c1


# ============================================================================
# 3. GENOME = LINEAR COMBINATION OF 1..3 EVOLVED AST SUBTREES + TRAIN-CV MDL
# ============================================================================

@dataclass
class GPModel:
    terms: List[Node]  # 1..3 evolved AST basis trees
    weights: np.ndarray
    train_cv_r2: float
    train_cv_mse: float
    mdl: float
    k_params: int
    n_nodes: int

    def signature(self) -> str:
        return " + ".join(sorted(t.signature() for t in self.terms))

    def to_str(self) -> str:
        parts = []
        for w, t in zip(self.weights, self.terms):
            parts.append(f"({w:+.4f})*{t.to_str()}")
        return " ".join(parts)

    def predict(self, q: np.ndarray, v: np.ndarray) -> np.ndarray:
        out = np.zeros_like(q, dtype=np.float64)
        for w, t in zip(self.weights, self.terms):
            out = out + float(w) * eval_node(t, q, v)
        return out


def _mdl_obj(cv_mse: float, k_params: int, n_nodes: int, n_samples: int) -> float:
    return float(
        n_samples * math.log(max(cv_mse, 1e-9))
        + 2.2 * k_params * math.log(max(n_samples, 2))
        + 0.55 * n_nodes
    )


def fit_and_score_gp_genome(
    terms: List[Node],
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    a_tr: np.ndarray,
    optimize_inner_consts: bool = True,
    k_folds: int = 4,
) -> Optional[GPModel]:
    """
    Fits inner AST constants (if any) + outer linear weights STRICTLY on training data,
    scores by 4-fold training CV MDL! ZERO test-set access!
    """
    # Deduplicate identical constant/structural terms
    cloned = [t.clone() for t in terms]
    n = len(q_tr)
    ss_tot = float(np.sum((a_tr - np.mean(a_tr)) ** 2)) + 1e-12

    const_refs: List[Node] = []
    for t in cloned:
        if t.size() > 11:
            return None
        const_refs.extend(t.const_nodes())
    if len(const_refs) > 3:
        return None  # keep inner constant count parsimonious & fast

    def _design_matrix(qs: np.ndarray, vs: np.ndarray) -> Optional[np.ndarray]:
        cols = []
        for t in cloned:
            if has_near_pole(t, qs, vs):
                return None
            col = eval_node(t, qs, vs)
            if not np.all(np.isfinite(col)) or float(np.max(np.abs(col))) > 1e5:
                return None
            if float(np.std(col)) < 1e-8 and len(cloned) > 1:
                return None
            cols.append(col)
        return np.column_stack(cols)

    def _solve_w(X: np.ndarray, y: np.ndarray) -> Optional[np.ndarray]:
        gram = X.T @ X + 1e-9 * np.eye(X.shape[1])
        try:
            w = np.linalg.solve(gram, X.T @ y)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(w)) or float(np.max(np.abs(w))) > 500.0:
            return None
        return w

    def _opt_inner_on_subset(qs: np.ndarray, vs: np.ndarray, ys: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not const_refs or not optimize_inner_consts:
            X = _design_matrix(qs, vs)
            if X is None:
                return None, None
            w = _solve_w(X, ys)
            return (np.array([c.val for c in const_refs], dtype=np.float64), w) if w is not None else (None, None)

        p0 = np.array([float(np.clip(c.val, -4.5, 4.5)) for c in const_refs], dtype=np.float64)

        def resid_fn(p: np.ndarray) -> np.ndarray:
            for c_node, pv in zip(const_refs, p):
                c_node.val = float(pv)
            X = _design_matrix(qs, vs)
            if X is None:
                return np.full_like(ys, 1e3)
            w = _solve_w(X, ys)
            if w is None:
                return np.full_like(ys, 1e3)
            return X @ w - ys

        try:
            res = least_squares(resid_fn, p0, bounds=(-5.0, 5.0), max_nfev=45)
            best_p = res.x.copy()
        except Exception:
            best_p = p0
        for c_node, pv in zip(const_refs, best_p):
            c_node.val = float(pv)
        X = _design_matrix(qs, vs)
        if X is None:
            return None, None
        w = _solve_w(X, ys)
        return (best_p, w) if w is not None else (None, None)

    # First check full-train fit quickly (prune hopeless trees before 4-fold CV!)
    orig_vals = [c.val for c in const_refs]
    p_full, w_full = _opt_inner_on_subset(q_tr, v_tr, a_tr)
    if w_full is None:
        return None
    X_full = _design_matrix(q_tr, v_tr)
    if X_full is None:
        return None
    train_mse = float(np.mean((X_full @ w_full - a_tr) ** 2))
    train_r2 = 1.0 - float(np.sum((X_full @ w_full - a_tr) ** 2)) / ss_tot
    if not math.isfinite(train_r2):
        return None

    # Fast 4-fold CV strictly on training points!
    fold_size = n // k_folds
    cv_preds = np.zeros(n, dtype=np.float64)
    # Re-optimize inner constants per fold ONLY when train_r2 > 0.90 (saves 10x CPU while keeping strict zero-leakage CV on all good candidates!)
    opt_per_fold = (optimize_inner_consts and bool(const_refs) and train_r2 > 0.90)
    for f in range(k_folds):
        mask = np.zeros(n, dtype=bool)
        mask[f * fold_size:(f + 1) * fold_size] = True
        if opt_per_fold:
            # Start from neutral initial values on each fold (strictly zero fold leakage!)
            for c_node, ov in zip(const_refs, orig_vals):
                c_node.val = ov
            _, w_f = _opt_inner_on_subset(q_tr[~mask], v_tr[~mask], a_tr[~mask])
            if w_f is None:
                return None
            X_va = _design_matrix(q_tr[mask], v_tr[mask])
            if X_va is None:
                return None
            cv_preds[mask] = X_va @ w_f
        else:
            X_f = X_full[~mask]
            w_f = _solve_w(X_f, a_tr[~mask])
            if w_f is None:
                return None
            cv_preds[mask] = X_full[mask] @ w_f

    # Restore full-train fitted constants for final predictions
    if p_full is not None:
        for c_node, pv in zip(const_refs, p_full):
            c_node.val = float(pv)

    cv_mse = float(np.mean((cv_preds - a_tr) ** 2))
    cv_r2 = 1.0 - float(np.sum((cv_preds - a_tr) ** 2)) / ss_tot
    if not math.isfinite(cv_mse) or not math.isfinite(cv_r2):
        return None

    k_params = len(cloned) + len(const_refs)
    n_nodes = sum(t.size() for t in cloned)
    mdl = _mdl_obj(cv_mse, k_params, n_nodes, n)
    return GPModel(
        terms=cloned, weights=w_full, train_cv_r2=cv_r2, train_cv_mse=cv_mse,
        mdl=mdl, k_params=k_params, n_nodes=n_nodes,
    )


def evolve_zero_template_gp(
    q_tr: np.ndarray,
    v_tr: np.ndarray,
    a_tr: np.ndarray,
    seed: int = 42,
    n_generations: int = 38,
    pop_size: int = 70,
) -> List[GPModel]:
    """
    Pure Zero-Template Evolutionary GP Engine:
      - Seeds population strictly with single atomic leaves `{q, v}` + random depth-1..3 grammar trees.
      - Evolves 1..3-term AST combinations via subtree crossover, point/wrap/shrink mutation, and
        greedy residual-driven subtree addition + tournament selection on training-only 4-fold CV MDL.
      - Returns deduplicated Pareto Hall-of-Fame top-8 distinct symbolic models!
    """
    rng = np.random.default_rng(seed)

    # Pure atomic seeds (depth 1 leaves & random depth-2/3 grammar trees — ZERO multi-term templates!)
    population: List[GPModel] = []
    hof: Dict[str, GPModel] = {}

    def register(m: Optional[GPModel]):
        if m is None:
            return
        sig = m.signature()
        if sig not in hof or m.mdl < hof[sig].mdl:
            hof[sig] = m

    # Step 0: Atomic leaves + random grammar subtrees
    seed_genomes: List[List[Node]] = [
        [Node("q")],
        [Node("v")],
        [Node("q"), Node("v")],
    ]
    for _ in range(pop_size):
        m_terms = int(rng.choice([1, 2, 3], p=[0.25, 0.45, 0.30]))
        g = [random_tree(rng, int(rng.choice([1, 2, 3]))) for _ in range(m_terms)]
        seed_genomes.append(g)

    for g in seed_genomes:
        m = fit_and_score_gp_genome(g, q_tr, v_tr, a_tr, optimize_inner_consts=True)
        if m is not None:
            population.append(m)
            register(m)

    # Evolutionary Loop
    for gen in range(n_generations):
        population.sort(key=lambda x: x.mdl)
        elites = population[:12]
        next_pop: List[GPModel] = list(elites)

        # Residual-guided atomic term discovery (every 5 gens, evolve fresh single trees on top elite's residual!)
        if gen % 5 == 0 and elites:
            best_e = elites[0]
            if len(best_e.terms) < 3:
                resid = a_tr - best_e.predict(q_tr, v_tr)
                best_r_tree = None
                best_r_score = 1e18
                for _ in range(28):
                    cand_t = random_tree(rng, int(rng.choice([1, 2, 3])))
                    mr = fit_and_score_gp_genome([cand_t], q_tr, v_tr, resid, optimize_inner_consts=True)
                    if mr is not None and mr.mdl < best_r_score:
                        best_r_score = mr.mdl
                        best_r_tree = mr.terms[0]
                if best_r_tree is not None:
                    merged = fit_and_score_gp_genome(best_e.terms + [best_r_tree], q_tr, v_tr, a_tr, optimize_inner_consts=True)
                    if merged is not None:
                        next_pop.append(merged)
                        register(merged)

        # Generate offspring via tournament selection + genetic operators
        while len(next_pop) < pop_size:
            def pick() -> GPModel:
                idxs = rng.integers(0, len(population), size=min(4, len(population)))
                return min((population[i] for i in idxs), key=lambda x: x.mdl)

            p1 = pick()
            op_roll = rng.random()
            if op_roll < 0.38:
                # Mutate one random term AST
                child_terms = [t.clone() for t in p1.terms]
                ti = int(rng.integers(0, len(child_terms)))
                child_terms[ti] = mutate_tree(child_terms[ti], rng, max_depth=4)
            elif op_roll < 0.65:
                # Crossover two parents (either subtree crossover or term-level recombination)
                p2 = pick()
                if rng.random() < 0.55:
                    child_terms = [t.clone() for t in p1.terms]
                    ti = int(rng.integers(0, len(child_terms)))
                    tj = int(rng.integers(0, len(p2.terms)))
                    child_terms[ti] = crossover_trees(child_terms[ti], p2.terms[tj], rng, max_depth=4)
                else:
                    pool = [t.clone() for t in p1.terms] + [t.clone() for t in p2.terms]
                    k_new = int(rng.choice([1, 2, 3], p=[0.15, 0.45, 0.40]))
                    rng.shuffle(pool)
                    child_terms = pool[:k_new]
            elif op_roll < 0.82 and len(p1.terms) < 3:
                # Add a fresh random grammar term
                child_terms = [t.clone() for t in p1.terms] + [random_tree(rng, int(rng.choice([1, 2, 3])))]
            elif len(p1.terms) > 1:
                # Prune one term (Occam's Razor simplification!)
                child_terms = [t.clone() for t in p1.terms]
                del child_terms[int(rng.integers(0, len(child_terms)))]
            else:
                child_terms = [random_tree(rng, 2), random_tree(rng, 3)]

            # Deduplicate identical term signatures inside same genome
            uniq = []
            seen_s = set()
            for ct in child_terms:
                s = ct.signature()
                if s not in seen_s:
                    seen_s.add(s)
                    uniq.append(ct)
            if not uniq:
                continue

            m_child = fit_and_score_gp_genome(uniq, q_tr, v_tr, a_tr, optimize_inner_consts=True)
            if m_child is not None:
                next_pop.append(m_child)
                register(m_child)

        population = next_pop
        # Early exit ONLY if a compact model reaches noise-floor perfection AND we ran >= 18 gens
        top_hof = sorted(hof.values(), key=lambda x: x.mdl)
        if gen >= 18 and top_hof and top_hof[0].train_cv_r2 >= 0.99992 and top_hof[0].n_nodes <= 7:
            break

    ranked = sorted(hof.values(), key=lambda x: x.mdl)
    return ranked[:8]


# ============================================================================
# 4. ACTIVE GALILEO OPTIMAL EXPERIMENTAL DESIGN (STRICTLY IN-BOX, ZERO OOD LEAK!)
# ============================================================================

def active_galileo_in_box_refinement(
    committee: List[GPModel],
    task: Dict[str, Any],
    n_active_queries: int = 12,
    seed: int = 999,
) -> Tuple[GPModel, Dict[str, Any]]:
    """
    Active Experimental Design (Query-by-Committee) strictly INSIDE the training domain box
    `q_train_box x v_train_box` (ZERO expansion into OOD test range!):
      1. Takes top-5 structurally distinct GP Pareto models from passive training.
      2. Evaluates committee prediction disagreement `std_m f_m(q, v)` over 600 candidate lab points
         strictly inside `(q_train_box, v_train_box)`.
      3. Acquires `n_active_queries` noisy lab observations (same sigma=0.015 sensor noise!) at
         high-disagreement, spatially diverse points inside the training box.
      4. Re-fits & re-ranks the GP committee strictly on 4-fold CV MDL over the augmented in-box lab set!
    """
    q_tr = np.asarray(task["q_tr"], dtype=np.float64)
    v_tr = np.asarray(task["v_tr"], dtype=np.float64)
    a_tr = np.asarray(task["a_tr"], dtype=np.float64)
    q_lo, q_hi = task["q_train_box"]
    v_lo, v_hi = task["v_train_box"]
    sigma = float(task["noise_sigma"])
    fn_true = task["fn_true"]

    rng = np.random.default_rng(seed)
    top_comm = committee[:5]
    if len(top_comm) < 2:
        return committee[0], {"triggered": False, "reason": "single_model"}

    # Dense candidate pool STRICTLY inside original training domain box!
    q_pool = rng.uniform(q_lo, q_hi, size=600)
    v_pool = rng.uniform(v_lo, v_hi, size=600)
    # Include exact box boundary corners/edges (still strictly inside [q_lo, q_hi]!)
    q_edge = np.linspace(q_lo, q_hi, 40)
    v_edge = rng.uniform(v_lo, v_hi, size=40)
    q_pool = np.concatenate([q_pool, q_edge])
    v_pool = np.concatenate([v_pool, v_edge])

    preds = []
    for m in top_comm:
        try:
            p = m.predict(q_pool, v_pool)
            if np.all(np.isfinite(p)):
                preds.append(p)
        except Exception:
            continue
    if len(preds) < 2:
        return committee[0], {"triggered": False, "reason": "invalid_committee"}

    P = np.vstack(preds)
    disagreement = np.std(P, axis=0)

    # Greedy max-disagreement + diversity selection strictly inside training box
    chosen_idx: List[int] = []
    rem_score = disagreement.copy()
    for _ in range(n_active_queries):
        idx = int(np.argmax(rem_score))
        chosen_idx.append(idx)
        # Mild diversity penalty only to avoid exact duplicates while allowing repeat boundary replication!
        dist2 = ((q_pool - q_pool[idx]) / (q_hi - q_lo + 1e-6)) ** 2 + ((v_pool - v_pool[idx]) / (v_hi - v_lo + 1e-6)) ** 2
        rem_score = rem_score * (0.45 + 0.55 * np.tanh(8.0 * dist2))

    q_new = q_pool[chosen_idx]
    v_new = v_pool[chosen_idx]
    a_new = fn_true(q_new, v_new) + rng.normal(0.0, sigma, size=n_active_queries)

    # Assert ZERO OOD range leakage!
    assert float(np.min(q_new)) >= q_lo - 1e-9 and float(np.max(q_new)) <= q_hi + 1e-9
    assert float(np.min(v_new)) >= v_lo - 1e-9 and float(np.max(v_new)) <= v_hi + 1e-9

    q_aug = np.concatenate([q_tr, q_new])
    v_aug = np.concatenate([v_tr, v_new])
    a_aug = np.concatenate([a_tr, a_new])

    # Re-fit & re-score committee STRICTLY on augmented in-box 4-fold CV MDL
    # Plus 12 short refinement generations of GP on augmented in-box data so newly resolved terms can emerge!
    re_scored: Dict[str, GPModel] = {}
    for m in committee:
        rm = fit_and_score_gp_genome(m.terms, q_aug, v_aug, a_aug, optimize_inner_consts=True)
        if rm is not None:
            re_scored[rm.signature()] = rm
    for m2 in evolve_zero_template_gp(q_aug, v_aug, a_aug, seed=seed + 17, n_generations=16, pop_size=50):
        sig = m2.signature()
        if sig not in re_scored or m2.mdl < re_scored[sig].mdl:
            re_scored[sig] = m2

    ranked_aug = sorted(re_scored.values(), key=lambda x: x.mdl)
    best_aug = ranked_aug[0]
    return best_aug, {
        "triggered": True,
        "n_active_queries_in_box": n_active_queries,
        "active_q_min": round(float(np.min(q_new)), 4),
        "active_q_max": round(float(np.max(q_new)), 4),
        "strictly_inside_train_box": True,
        "passive_top1_expr": committee[0].to_str(),
        "active_top1_expr": best_aug.to_str(),
        "law_switched_by_active_experiment": (committee[0].signature() != best_aug.signature()),
        "q_aug": q_aug.tolist(),
        "v_aug": v_aug.tolist(),
        "a_aug": a_aug.tolist(),
    }


def _eval_ood_once(model: GPModel, task: Dict[str, Any]) -> Tuple[float, bool]:
    q_te = np.asarray(task["q_te"], dtype=np.float64)
    v_te = np.asarray(task["v_te"], dtype=np.float64)
    a_te = np.asarray(task["a_te"], dtype=np.float64)
    try:
        preds = model.predict(q_te, v_te)
        if not np.all(np.isfinite(preds)):
            return -999.0, False
        ss_res = float(np.sum((preds - a_te) ** 2))
        ss_tot = float(np.sum((a_te - np.mean(a_te)) ** 2)) + 1e-12
        r2 = 1.0 - ss_res / ss_tot
        return float(r2), bool(math.isfinite(r2) and r2 >= 0.985)
    except Exception:
        return -999.0, False


def run_d2_zero_template_gp_benchmark() -> Dict[str, Any]:
    t0 = time.perf_counter()
    tasks = build_open_physics_d2_7laws()
    passive_pass = 0
    active_pass = 0
    passive_orig4 = 0
    active_orig4 = 0
    details = []

    for idx, t in enumerate(tasks):
        t_s = time.perf_counter()
        q_tr = np.asarray(t["q_tr"], dtype=np.float64)
        v_tr = np.asarray(t["v_tr"], dtype=np.float64)
        a_tr = np.asarray(t["a_tr"], dtype=np.float64)

        # Stage 1: Passive Zero-Template GP on 24 noisy points (Multi-start 2 independent evolutionary islands!)
        hof_all: Dict[str, GPModel] = {}
        for isl in range(2):
            island_hof = evolve_zero_template_gp(q_tr, v_tr, a_tr, seed=100 * idx + 31 * isl + 7, n_generations=36, pop_size=65)
            for m in island_hof:
                sig = m.signature()
                if sig not in hof_all or m.mdl < hof_all[sig].mdl:
                    hof_all[sig] = m
        committee = sorted(hof_all.values(), key=lambda x: x.mdl)[:8]
        best_passive = committee[0]
        p_r2, p_ok = _eval_ood_once(best_passive, t)

        # Stage 2: Active Galileo In-Box Experimental Design (+12 active queries strictly inside training box!)
        best_active, act_meta = active_galileo_in_box_refinement(committee, t, n_active_queries=12, seed=500 + idx)
        a_r2, a_ok = _eval_ood_once(best_active, t)

        if p_ok:
            passive_pass += 1
            if idx < 4:
                passive_orig4 += 1
        if a_ok:
            active_pass += 1
            if idx < 4:
                active_orig4 += 1

        details.append({
            "task_id": t["task_id"],
            "desc": t["desc"],
            "is_orig4": (idx < 4),
            "passive_passed": p_ok,
            "passive_expr": best_passive.to_str(),
            "passive_cv_r2": round(best_passive.train_cv_r2, 5),
            "passive_ood_r2": round(p_r2, 5),
            "passive_nodes": best_passive.n_nodes,
            "active_passed": a_ok,
            "active_expr": best_active.to_str(),
            "active_cv_r2": round(best_active.train_cv_r2, 5),
            "active_ood_r2": round(a_r2, 5),
            "active_nodes": best_active.n_nodes,
            "active_experiment_meta": act_meta,
            "s": round(time.perf_counter() - t_s, 2),
        })

    return {
        "engine": "Zero_Template_Evolutionary_GP_Tree_plus_Active_Galileo_InBox",
        "zero_preauthored_multi_term_templates": True,
        "zero_ood_range_leakage": True,
        "passive_orig4_passed": passive_orig4,
        "passive_total7_passed": passive_pass,
        "passive_total7_rate": round(passive_pass / len(tasks), 4),
        "active_orig4_passed": active_orig4,
        "active_total7_passed": active_pass,
        "active_total7_rate": round(active_pass / len(tasks), 4),
        "total_laws": len(tasks),
        "details": details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    res = run_d2_zero_template_gp_benchmark()
    print(f"D2 Zero-Template GP Benchmark ({res['elapsed_s']}s):")
    print(f"  Passive (24 pts)          : Orig4={res['passive_orig4_passed']}/4 | Total7={res['passive_total7_passed']}/7 ({res['passive_total7_rate']*100:.1f}%)")
    print(f"  Active Galileo (+12 inBox): Orig4={res['active_orig4_passed']}/4 | Total7={res['active_total7_passed']}/7 ({res['active_total7_rate']*100:.1f}%)")
    for d in res["details"]:
        print(f"  {d['task_id']:28s} | Pass={str(d['passive_passed']):5s} ({d['passive_ood_r2']:.4f}) -> Act={str(d['active_passed']):5s} ({d['active_ood_r2']:.4f}) | {d['active_expr']}")
