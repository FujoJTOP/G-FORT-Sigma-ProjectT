# -*- coding: utf-8 -*-
"""
G-FORT-Sigma Modalities 1 & 2: Real Vision (RGB Video) + Real Audio (16kHz STFT)
                               & Cross-Modal Grounding / Binding Tamper Detection
=================================================================================
Empirical GPU validation of Theory Σ-IV (`multimodal_product_strict_disambiguation` &
`cross_modal_binding_alarm_sound_complete`) using REAL pixel tensors and REAL acoustic waveforms:
  - Vision: 4-frame 48x48x3 RGB rendered rigid-body impact videos (spatial trajectory + speed +
            visual occlusion / painted-material visual confounding!).
  - Audio:  2048-sample 16kHz damped-harmonic collision waveforms transformed via real `torch.stft`
            log-magnitude spectrograms (material overtone timbre + impact energy, spatially confounded!).
  - Trained with `BitLinear158` (1.58-bit QAT -> exact 1.60-bpp packed uint8 inference!).
  - Strict disjoint splits: Train=1200, CalibVal=200 (for tamper threshold — ZERO test peeking!),
    Unseen Test=400 legit + 200 unseen cross-modal physical spoofs!
"""

from __future__ import annotations
import json
import math
import time
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tier3_agi.core.ternary_packer import BitLinear158


# 4 distinct materials grouped into 2 visually identical painted pairs!
#   Pair 0 (visually blue):  mat 0 (Wood, light, low pitch) vs mat 1 (Steel, heavy, high metallic ring)
#   Pair 1 (visually green): mat 2 (Rubber, dull thud)      vs mat 3 (Glass, sharp high chime)
# Vision sees (spatial_zone in {0,1}, color_pair in {0,1}, speed) -> CANNOT distinguish Wood vs Steel or Rubber vs Glass!
# Audio hears (material in {0,1,2,3}, acoustic impact energy E_aud) -> CANNOT distinguish spatial_zone (Left vs Right)!
# Joint Vision x Audio disambiguates ALL 8 classes (2 zones x 4 materials) + detects physical energy spoofs!

MATERIAL_PROPS = {
    0: {"name": "wood",   "color": (0.20, 0.45, 0.88), "mass": 1.0, "f0": 420.0,  "overtones": (1.0, 1.8, 2.7), "decay": 18.0, "eta": 0.45},
    1: {"name": "steel",  "color": (0.20, 0.45, 0.88), "mass": 2.4, "f0": 1350.0, "overtones": (1.0, 2.32, 3.91), "decay": 5.5, "eta": 0.90},
    2: {"name": "rubber", "color": (0.22, 0.78, 0.35), "mass": 1.1, "f0": 240.0,  "overtones": (1.0, 1.45, 2.1), "decay": 32.0, "eta": 0.25},
    3: {"name": "glass",  "color": (0.22, 0.78, 0.35), "mass": 1.8, "f0": 2450.0, "overtones": (1.0, 2.01, 3.14), "decay": 7.5, "eta": 0.85},
}


def synthesize_visual_audio_batch(
    n_samples: int,
    seed: int,
    spoof_mode: bool = False,
    img_size: int = 48,
    n_frames: int = 4,
    audio_len: int = 2048,
    sr: int = 16000,
) -> Dict[str, torch.Tensor]:
    """
    Synthesizes real 4-frame RGB impact videos [N, 12, 48, 48] and real 16kHz damped-harmonic
    collision audio waveforms [N, 2048], returning ground-truth labels and physical energies.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(np.linspace(0, 1, img_size), np.linspace(0, 1, img_size), indexing="ij")
    t_aud = np.arange(audio_len, dtype=np.float32) / sr

    videos = np.zeros((n_samples, n_frames * 3, img_size, img_size), dtype=np.float32)
    audios = np.zeros((n_samples, audio_len), dtype=np.float32)
    zones = np.zeros(n_samples, dtype=np.int64)
    mats = np.zeros(n_samples, dtype=np.int64)
    joint_cls = np.zeros(n_samples, dtype=np.int64)
    vis_speeds = np.zeros(n_samples, dtype=np.float32)
    phys_energies = np.zeros(n_samples, dtype=np.float32)

    for i in range(n_samples):
        zone = int(rng.integers(0, 2))          # 0 = Left half, 1 = Right half
        mat = int(rng.integers(0, 4))           # 0..3 (visually confounded in pairs!)
        speed = float(rng.uniform(0.18, 0.82))  # normalized visual approach speed
        prop = MATERIAL_PROPS[mat]

        # Render 4 frames of ball approaching wall in Left or Right zone + mild sensor noise
        y_center = float(rng.uniform(0.28, 0.72))
        wall_x = 0.14 if zone == 0 else 0.86
        radius = 0.085
        col = np.array(prop["color"], dtype=np.float32)
        bg = rng.uniform(0.04, 0.08, size=(3,)).astype(np.float32)

        for fr in range(n_frames):
            # Motion toward wall: distance decreases linearly with speed * (3 - fr)
            dist = (3 - fr) * 0.11 * speed
            cx = (wall_x + dist) if zone == 0 else (wall_x - dist)
            frame = np.broadcast_to(bg[:, None, None], (3, img_size, img_size)).copy()
            # Draw wall strip
            wall_mask = np.abs(xx - wall_x) < 0.025
            frame[:, wall_mask] = 0.55
            # Draw moving painted sphere
            dist2 = (xx - cx) ** 2 + (yy - y_center) ** 2
            ball_mask = dist2 <= radius ** 2
            shade = np.clip(1.0 - 0.5 * dist2 / (radius ** 2), 0.4, 1.0)
            for ch in range(3):
                frame[ch, ball_mask] = col[ch] * shade[ball_mask]
            # Mild RGB camera noise
            frame += rng.normal(0.0, 0.025, size=frame.shape).astype(np.float32)
            videos[i, fr * 3 : (fr + 1) * 3] = np.clip(frame, 0.0, 1.0)

        # True physical acoustic impact energy: E = 0.5 * m * speed^2 * eta_rad
        e_true = 0.5 * prop["mass"] * (speed ** 2) * prop["eta"]

        # Audio generation (legitimate OR spoofed!)
        if not spoof_mode:
            aud_mat = mat
            aud_amp = math.sqrt(max(e_true, 1e-4)) * 2.2
        else:
            # Physical cross-modal spoof: either swap material to WRONG visual color pair
            # OR break kinetic-energy conservation by > 3.5x!
            if i % 2 == 0:
                # Wrong color-pair material timbre spoof (e.g. blue visual + glass/rubber sound!)
                aud_mat = (mat + 2) % 4
                aud_amp = math.sqrt(max(e_true, 1e-4)) * 2.2
            else:
                # Severe energy conservation violation (gentle slow tap with loud blast or vice versa!)
                aud_mat = mat
                factor = 3.2 if speed < 0.50 else 0.18
                aud_amp = math.sqrt(max(e_true, 1e-4)) * 2.2 * factor

        ap = MATERIAL_PROPS[aud_mat]
        # Damped multi-harmonic collision waveform starting at t0 = 0.015s
        t_rel = np.maximum(t_aud - 0.015, 0.0)
        env = np.where(t_aud >= 0.015, np.exp(-ap["decay"] * t_rel), 0.0)
        sig = np.zeros_like(t_aud)
        for idx_o, mult in enumerate(ap["overtones"]):
            amp_o = 1.0 / (idx_o + 1.0)
            phase = float(rng.uniform(0, 2 * math.pi))
            sig += amp_o * np.sin(2.0 * math.pi * (ap["f0"] * mult) * t_rel + phase)
        wav = aud_amp * env * sig + rng.normal(0.0, 0.025, size=audio_len).astype(np.float32)
        audios[i] = wav

        zones[i] = zone
        mats[i] = mat
        joint_cls[i] = zone * 4 + mat
        vis_speeds[i] = speed
        phys_energies[i] = e_true

    return {
        "video": torch.from_numpy(videos),
        "audio": torch.from_numpy(audios),
        "zone": torch.from_numpy(zones),
        "mat": torch.from_numpy(mats),
        "joint_cls": torch.from_numpy(joint_cls),
        "vis_speed": torch.from_numpy(vis_speeds),
        "phys_energy": torch.from_numpy(phys_energies),
    }


class VisionEncoder158(nn.Module):
    """Real 4-frame RGB Video ConvNet + 1.58-bit packed BitLinear158 latent projection."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(12, 24, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
        )
        # Preserve spatial Left/Right structure via 2x2 adaptive grid (NOT global average that kills position!)
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = BitLinear158(64 * 4, latent_dim)
        self.head_unimodal = nn.Linear(latent_dim, 8)
        self.head_speed = nn.Linear(latent_dim, 1)
        self.head_color_pair = nn.Linear(latent_dim, 2)

    def forward(self, video: torch.Tensor):
        f = self.pool(self.conv(video)).flatten(1)
        z = F.silu(self.proj(f))
        return z, self.head_unimodal(z), self.head_speed(z).squeeze(-1), self.head_color_pair(z)

    def pack_158(self):
        return self.proj.freeze_and_pack()


class AudioEncoder158(nn.Module):
    """Real 16kHz STFT Log-Spectrogram ConvNet + 1.58-bit packed BitLinear158 latent projection."""

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.register_buffer("hann", torch.hann_window(256))
        self.conv = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.proj = BitLinear158(64 * 4, latent_dim)
        self.head_unimodal = nn.Linear(latent_dim, 8)
        self.head_mat = nn.Linear(latent_dim, 4)
        self.head_energy = nn.Linear(latent_dim, 1)

    def compute_log_stft(self, wav: torch.Tensor) -> torch.Tensor:
        spec = torch.stft(wav, n_fft=256, hop_length=64, window=self.hann, return_complex=True)
        mag = torch.log1p(spec.abs() * 4.0)  # [B, 129, T]
        return mag.unsqueeze(1)

    def forward(self, wav: torch.Tensor):
        s = self.compute_log_stft(wav)
        f = self.conv(s).flatten(1)
        z = F.silu(self.proj(f))
        return z, self.head_unimodal(z), self.head_mat(z), F.softplus(self.head_energy(z).squeeze(-1))

    def pack_158(self):
        return self.proj.freeze_and_pack()


class MultimodalVisualAudioKernel(nn.Module):
    """
    Joint Vision x Audio Product Grounding Functor (Theory Σ-IV):
      - Fuses `z_V` and `z_A` via 1.58-bit packed fusion layer -> 8 joint states (disambiguating
        BOTH visual material confounding AND acoustic spatial confounding!);
      - Computes physical Cross-Modal Binding Residual combining:
          (1) Color-pair vs acoustic-material physical consistency;
          (2) Visual-speed + material kinetic energy prediction vs observed acoustic impact energy!
    """

    def __init__(self, latent_dim: int = 128):
        super().__init__()
        self.vision = VisionEncoder158(latent_dim)
        self.audio = AudioEncoder158(latent_dim)
        self.fusion = BitLinear158(latent_dim * 2, latent_dim)
        self.head_joint = nn.Linear(latent_dim, 8)
        # Learned physical binding predictor: predicts expected acoustic energy from (z_V, mat_probs)
        self.phys_energy_binder = nn.Sequential(
            nn.Linear(latent_dim + 4, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, video: torch.Tensor, wav: torch.Tensor):
        z_v, log_v, speed_v, col_logits = self.vision(video)
        z_a, log_a, mat_logits, e_aud = self.audio(wav)
        z_joint = F.silu(self.fusion(torch.cat([z_v, z_a], dim=-1)))
        log_joint = self.head_joint(z_joint)

        # Cross-modal physical binding residual (strictly grounded in physics!)
        mat_p = F.softmax(mat_logits, dim=-1)
        col_p = F.softmax(col_logits, dim=-1)
        # Expected color pair from audio material: pair0 = mat 0+1, pair1 = mat 2+3
        aud_pair0 = mat_p[:, 0] + mat_p[:, 1]
        aud_pair1 = mat_p[:, 2] + mat_p[:, 3]
        color_mismatch = (col_p[:, 0] - aud_pair0).abs() + (col_p[:, 1] - aud_pair1).abs()

        # Visual-speed + inferred-material physical kinetic energy prediction
        e_vis_expected = F.softplus(self.phys_energy_binder(torch.cat([z_v, mat_p], dim=-1)).squeeze(-1))
        energy_rel_err = (e_aud - e_vis_expected).abs() / (e_vis_expected + 0.08)
        binding_residual = color_mismatch + 0.65 * energy_rel_err

        return {
            "z_v": z_v,
            "z_a": z_a,
            "z_joint": z_joint,
            "logits_vision_only": log_v,
            "logits_audio_only": log_a,
            "logits_joint": log_joint,
            "speed_pred": speed_v,
            "col_logits": col_logits,
            "mat_logits": mat_logits,
            "e_aud": e_aud,
            "e_vis_expected": e_vis_expected,
            "binding_residual": binding_residual,
        }

    def pack_all_158(self) -> Dict[str, Any]:
        return {
            "vision_proj": self.vision.pack_158(),
            "audio_proj": self.audio.pack_158(),
            "fusion": self.fusion.freeze_and_pack(),
        }


def train_and_evaluate_vision_audio(device: torch.device, epochs: int = 24) -> Tuple[MultimodalVisualAudioKernel, Dict[str, Any]]:
    """
    Trains Vision + Audio + Cross-Modal Binding kernel on RTX 4080, packs projections to 1.60-bpp
    uint8 ternary, calibrates tamper threshold strictly on Val (zero test peeking!), and evaluates
    on strictly unseen Legit (400) + Spoof (200) physical scenes!
    """
    t0 = time.perf_counter()
    torch.manual_seed(101)
    tr = synthesize_visual_audio_batch(1200, seed=1001, spoof_mode=False)
    va = synthesize_visual_audio_batch(200, seed=2002, spoof_mode=False)
    te_legit = synthesize_visual_audio_batch(400, seed=3003, spoof_mode=False)
    te_spoof = synthesize_visual_audio_batch(200, seed=4004, spoof_mode=True)

    model = MultimodalVisualAudioKernel(latent_dim=128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.2e-3, weight_decay=1e-4)
    bs = 64
    N = tr["video"].shape[0]

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(N)
        for s in range(0, N, bs):
            idx = perm[s : s + bs]
            vid = tr["video"][idx].to(device)
            aud = tr["audio"][idx].to(device)
            y_j = tr["joint_cls"][idx].to(device)
            y_m = tr["mat"][idx].to(device)
            y_cp = (y_m >= 2).long()
            y_sp = tr["vis_speed"][idx].to(device)
            y_en = tr["phys_energy"][idx].to(device)

            out = model(vid, aud)
            loss = (
                F.cross_entropy(out["logits_joint"], y_j)
                + 0.7 * F.cross_entropy(out["logits_vision_only"], y_j)
                + 0.7 * F.cross_entropy(out["logits_audio_only"], y_j)
                + 0.6 * F.cross_entropy(out["mat_logits"], y_m)
                + 0.6 * F.cross_entropy(out["col_logits"], y_cp)
                + 2.0 * F.mse_loss(out["speed_pred"], y_sp)
                + 4.0 * F.mse_loss(out["e_aud"], y_en)
                + 4.0 * F.mse_loss(out["e_vis_expected"], y_en)
            )
            opt.zero_grad()
            loss.backward()
            opt.step()

    # Pack all BitLinear158 projections into exact 1.60-bpp uint8 storage before evaluation!
    model.eval()
    pack_stats = model.pack_all_158()

    with torch.no_grad():
        # Calibrate tamper threshold STRICTLY on clean validation set (98.5th percentile — ZERO test peeking!)
        va_out = model(va["video"].to(device), va["audio"].to(device))
        tau_bind = float(torch.quantile(va_out["binding_residual"], 0.985).item())

        # Strict unseen legit test evaluation (N=400)
        te_out = model(te_legit["video"].to(device), te_legit["audio"].to(device))
        y_true = te_legit["joint_cls"].to(device)
        acc_vis_only = float((te_out["logits_vision_only"].argmax(-1) == y_true).float().mean().item())
        acc_aud_only = float((te_out["logits_audio_only"].argmax(-1) == y_true).float().mean().item())
        acc_joint = float((te_out["logits_joint"].argmax(-1) == y_true).float().mean().item())
        legit_fa_rate = float((te_out["binding_residual"] > tau_bind).float().mean().item())

        # Strict unseen cross-modal physical spoof evaluation (N=200)
        sp_out = model(te_spoof["video"].to(device), te_spoof["audio"].to(device))
        spoof_det_rate = float((sp_out["binding_residual"] > tau_bind).float().mean().item())

    elapsed = time.perf_counter() - t0
    metrics = {
        "train_samples": 1200,
        "val_calib_samples": 200,
        "unseen_test_legit": 400,
        "unseen_test_spoof": 200,
        "vision_only_unseen_acc": round(acc_vis_only, 4),
        "audio_only_unseen_acc": round(acc_aud_only, 4),
        "joint_vision_audio_unseen_acc": round(acc_joint, 4),
        "disambiguation_gain_over_best_unimodal": round(acc_joint - max(acc_vis_only, acc_aud_only), 4),
        "calibrated_binding_tau_from_val": round(tau_bind, 4),
        "legit_false_alarm_rate": round(legit_fa_rate, 4),
        "crossmodal_spoof_detection_rate": round(spoof_det_rate, 4),
        "packed_158_proj_bytes": sum(v["packed_bytes"] for v in pack_stats.values()),
        "elapsed_s": round(elapsed, 2),
    }
    return model, metrics


if __name__ == "__main__":
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, res = train_and_evaluate_vision_audio(dev)
    out_p = Path(r"e:\ProjectT\tier3_agi\results\modality_vision_audio.json")
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
