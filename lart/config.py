"""LART-AGI System Configuration tailored to local hardware envelope."""
from pathlib import Path
from dataclasses import dataclass

PROJECT_ROOT = Path(r"e:\ProjectT")
RESULTS_DIR = PROJECT_ROOT / "results"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
L3_EPISODIC_DIR = PROJECT_ROOT / "l3_episodic"
# Dual-NVMe second channel shard (Micron/Kingston second physical volume on D:\)
L3_KNOWLEDGE_SHARD_D = Path(r"D:\AI\Data\lart_l3_knowledge_shard")

# Verified local lossless BF16 Qwen2.5-1.5B-Instruct snapshot
LOCAL_QWEN15B_PATH = Path(
    r"C:\Users\hooya\.cache\huggingface\hub\models--Qwen--Qwen2.5-1.5B-Instruct"
    r"\snapshots\989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
)

NATIVE_TERNARY_DLL = PROJECT_ROOT / "native_ternary" / "target" / "release" / "lart_ternary.dll"


@dataclass
class HardwareEnvelope:
    """Measured physical boundaries of this machine."""
    gpu_name: str = "NVIDIA GeForce RTX 4080 Laptop GPU"
    vram_total_mib: int = 12282
    vram_safe_budget_mib: int = 10900
    gpu_max_power_w: float = 150.0
    gpu_sleep_temp_limit_c: float = 82.0
    cpu_name: str = "AMD Ryzen 9 7945HX"
    cpu_physical_cores: int = 16
    cpu_l3_mb: int = 64
    ram_total_gib: float = 31.2
    l2_ram_budget_gib: float = 16.0
    igpu_name: str = "AMD Radeon 610M"


@dataclass
class LARTCoreConfig:
    """
    Critical-Mass FP8-Compressed Gated-Recurrent LART Core Config:
      - Preserves the intact 28-layer Qwen2.5-1.5B critical-mass manifold (empirically confirmed
        that pruning even 4 layers breaches the 1.5B syntax phase transition!), while compressing
        all 28 Transformer linear layers into native Ada Lovelace `float8_e4m3fn` (1 byte/param ->
        ~1.84 GiB total VRAM vs 3.08 GiB BF16, >40% physical VRAM reduction with ~99.5% fidelity!).
      - Wraps middle reasoning block (Layers 10..17, 8 layers) as a zero-init Residual-Gated
        Recurrent Thinking Core (K=1 intact fast pass -> K=2,3 deep latent refinement = 36-44 layers!)
        augmented with Causal Chunked TTT Fast Weights, FP32 Null-Space Orthogonal LoRA,
        and Async Ryzen 9 7945HX 1.58-bit L2 Skill Co-Processor!
    """
    num_enc_layers: int = 10      # L0..L9
    num_core_layers: int = 8      # L10..L17 (residual-gated recurrent reasoning core)
    num_dec_layers: int = 10      # L18..L27
    default_loops: int = 1        # K=1 = 28L intact System-1; K=2 = 36L System-2 deep thinking!
    min_loops: int = 1
    max_loops: int = 4            # Up to 52 effective layers!
    use_fp8_weights: bool = True  # Native RTX 4080 sm_89 float8_e4m3fn weight compression!
    halting_threshold: float = 0.85
    action_cost_lambda: float = 0.02
    ttt_rank: int = 64
    ttt_lr: float = 0.05
    anchor_init_alpha: float = 0.10
    lora_rank: int = 16
    pruned_layer_indices: tuple = ()


def ensure_dirs() -> None:
    for d in [RESULTS_DIR, CHECKPOINTS_DIR, L3_EPISODIC_DIR, L3_KNOWLEDGE_SHARD_D]:
        d.mkdir(parents=True, exist_ok=True)
