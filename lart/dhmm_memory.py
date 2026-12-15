"""
DHMM: Differentiable Hierarchical Memory Manifold (L2 DDR5 + L3 Dual-NVMe Striped Store).

- L2 RAM: Causal/Semantic Vector Memory + Executable Skill Registry (sub-ms retrieval).
- L3 Dual-NVMe:
    Channel A (E:\ProjectT\l3_episodic): Verified episodic Wake trajectories & Wake-Sleep audit log.
    Channel B (D:\AI\Data\lart_l3_knowledge_shard): Structured knowledge & crystallized skill snapshots.
  Supports concurrent multi-drive async I/O across both PCIe Gen4 NVMe controllers!
"""
from __future__ import annotations
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from lart.config import L3_EPISODIC_DIR, L3_KNOWLEDGE_SHARD_D, ensure_dirs


@dataclass
class EpisodicRecord:
    episode_id: str
    cycle: int
    domain: str
    task_id: str
    prompt: str
    solution_code: str
    reasoning_trace: str
    verified: bool
    loops_used: int
    attempts_used: int
    reward: float
    timestamp: float

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class CrystallizedSkill:
    skill_id: str
    domain: str
    description: str
    helper_code: str
    source_task_id: str
    verified_uses: int
    created_cycle: int


class DualNVMeMemoryManifold:
    """
    L2 RAM vector/causal index backed by L3 Dual-NVMe (E: + D:) striped persistence.
    Zero external DB server required; pure memory-mapped/JSONL + vectorized cosine index.
    """
    def __init__(self, embed_dim: int = 256):
        ensure_dirs()
        self.embed_dim = embed_dim
        self.e_dir = L3_EPISODIC_DIR
        self.d_dir = L3_KNOWLEDGE_SHARD_D
        self.episodes_file = self.e_dir / "verified_episodes.jsonl"
        self.skills_file = self.d_dir / "crystallized_skills.jsonl"
        self.causal_graph_file = self.d_dir / "causal_rules.json"

        self._episodes: List[EpisodicRecord] = []
        self._ep_vecs: List[np.ndarray] = []
        self._skills: Dict[str, CrystallizedSkill] = {}
        self._skill_vecs: Dict[str, np.ndarray] = {}
        self._causal_rules: Dict[str, List[str]] = {}
        self._io_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="lart_nvme")
        self._load_existing()

    def _hash_embed(self, text: str) -> np.ndarray:
        """
        Deterministic fast character/token n-gram projection into R^{embed_dim}.
        Always available even before GPU model loads; can be upgraded with neural hidden states.
        """
        vec = np.zeros(self.embed_dim, dtype=np.float32)
        lower = text.lower()
        tokens = lower.split()
        # Word unigrams + bigrams + char 3-grams for code/math similarity
        features = list(tokens)
        for i in range(len(tokens) - 1):
            features.append(tokens[i] + "_" + tokens[i + 1])
        for tok in tokens[:80]:
            for j in range(max(0, len(tok) - 2)):
                features.append(tok[j : j + 3])
        for feat in features:
            h = int(hashlib.blake2b(feat.encode("utf-8"), digest_size=8).hexdigest(), 16)
            idx = h % self.embed_dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec /= norm
        return vec

    def _load_existing(self) -> None:
        if self.episodes_file.exists():
            for line in self.episodes_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    rec = EpisodicRecord(**d)
                    self._episodes.append(rec)
                    self._ep_vecs.append(self._hash_embed(rec.domain + " " + rec.prompt))
                except Exception:
                    continue
        if self.skills_file.exists():
            for line in self.skills_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    sk = CrystallizedSkill(**d)
                    self._skills[sk.skill_id] = sk
                    self._skill_vecs[sk.skill_id] = self._hash_embed(
                        sk.domain + " " + sk.description + " " + sk.helper_code
                    )
                except Exception:
                    continue
        if self.causal_graph_file.exists():
            try:
                self._causal_rules = json.loads(self.causal_graph_file.read_text(encoding="utf-8"))
            except Exception:
                self._causal_rules = {}

    def record_verified_episode(self, rec: EpisodicRecord) -> None:
        """Verifiable-Only Gate: ONLY externally verified trajectories enter L3 replay memory!"""
        if not rec.verified:
            return
        self._episodes.append(rec)
        self._ep_vecs.append(self._hash_embed(rec.domain + " " + rec.prompt))
        with self.episodes_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")

    def crystallize_skill(
        self, domain: str, description: str, helper_code: str, source_task_id: str, cycle: int
    ) -> CrystallizedSkill:
        """Persist a verified reusable Python pattern/skill to Channel B (D: NVMe shard)."""
        sid = hashlib.sha1((domain + ":" + helper_code.strip()).encode("utf-8")).hexdigest()[:12]
        if sid in self._skills:
            self._skills[sid].verified_uses += 1
            return self._skills[sid]
        sk = CrystallizedSkill(
            skill_id=sid,
            domain=domain,
            description=description,
            helper_code=helper_code,
            source_task_id=source_task_id,
            verified_uses=1,
            created_cycle=cycle,
        )
        self._skills[sid] = sk
        self._skill_vecs[sid] = self._hash_embed(domain + " " + description + " " + helper_code)
        with self.skills_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(sk), ensure_ascii=False) + "\n")
        return sk

    def record_causal_lesson(self, error_signature: str, fix_rule: str) -> None:
        rules = self._causal_rules.setdefault(error_signature, [])
        if fix_rule not in rules:
            rules.append(fix_rule)
            self.causal_graph_file.write_text(
                json.dumps(self._causal_rules, indent=2, ensure_ascii=False), encoding="utf-8"
            )

    def retrieve_similar_episodes(
        self, query: str, top_k: int = 2, exclude_task_id: Optional[str] = None
    ) -> List[Tuple[float, EpisodicRecord]]:
        """Retrieve relevant past verified solutions (strictly excluding same task_id to prevent leakage!)."""
        if not self._episodes:
            return []
        q = self._hash_embed(query)
        mat = np.stack(self._ep_vecs, axis=0)  # [N, D]
        sims = mat @ q
        order = np.argsort(-sims)
        out = []
        for idx in order:
            ep = self._episodes[int(idx)]
            if exclude_task_id and ep.task_id == exclude_task_id:
                continue
            out.append((float(sims[int(idx)]), ep))
            if len(out) >= top_k:
                break
        return out

    def retrieve_relevant_skills(self, query: str, top_k: int = 2) -> List[Tuple[float, CrystallizedSkill]]:
        if not self._skills:
            return []
        q = self._hash_embed(query)
        scored = []
        for sid, vec in self._skill_vecs.items():
            scored.append((float(np.dot(q, vec)), self._skills[sid]))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored[:top_k]

    def get_verified_episodes(self, max_count: Optional[int] = None) -> List[EpisodicRecord]:
        eps = [e for e in self._episodes if e.verified]
        if max_count is not None:
            return eps[-max_count:]
        return eps

    def benchmark_dual_nvme_io(self, blob_mb: int = 64) -> Dict[str, float]:
        """Measure real parallel read/write throughput across BOTH physical NVMe volumes (E: + D:)."""
        e_blob = self.e_dir / "_io_bench_e.bin"
        d_blob = self.d_dir / "_io_bench_d.bin"
        payload = np.random.default_rng(0).integers(0, 255, size=blob_mb * 1024 * 1024, dtype=np.uint8).tobytes()

        def _write(p: Path) -> float:
            t0 = time.perf_counter()
            p.write_bytes(payload)
            return time.perf_counter() - t0

        def _read(p: Path) -> float:
            t0 = time.perf_counter()
            _ = p.read_bytes()
            return time.perf_counter() - t0

        tw0 = time.perf_counter()
        fe = self._io_pool.submit(_write, e_blob)
        fd = self._io_pool.submit(_write, d_blob)
        _, _ = fe.result(), fd.result()
        tw = time.perf_counter() - tw0

        tr0 = time.perf_counter()
        re = self._io_pool.submit(_read, e_blob)
        rd = self._io_pool.submit(_read, d_blob)
        _, _ = re.result(), rd.result()
        tr = time.perf_counter() - tr0

        e_blob.unlink(missing_ok=True)
        d_blob.unlink(missing_ok=True)

        total_mb = blob_mb * 2
        return {
            "channels": "E: (episodic) + D: (knowledge shard)",
            "dual_write_mb_s": round(total_mb / max(tw, 1e-6), 1),
            "dual_read_mb_s": round(total_mb / max(tr, 1e-6), 1),
        }

    def stats(self) -> Dict[str, int]:
        return {
            "verified_episodes_on_E": len(self._episodes),
            "crystallized_skills_on_D": len(self._skills),
            "causal_rules_on_D": len(self._causal_rules),
        }
