#!/usr/bin/env python3
"""
ProjectT Milestone AK — Zero-Torch Godot 4.7.2 + Jolt 3D Dual-Kernel IPC Client.

Launches local Godot v4.7.2-stable Mono with Vulkan Forward+ PBR (or GL Compatibility)
and Jolt Physics 3D, connects over 127.0.0.1 length-prefixed JSON + binary RGB8 TCP,
synchronizes MuJoCo 4.1.0 heavy-contact rigid-body transforms into Godot PBR, steps
native Jolt 3D room spatial interaction, and audits GPU VRAM & optical pixel quality.
"""

from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

DEFAULT_GODOT_EXE = Path(
    r"C:\Users\hooya\AppData\Local\Microsoft\WinGet\Packages"
    r"\GodotEngine.GodotEngine.Mono_Microsoft.Winget.Source_8wekyb3d8bbwe"
    r"\Godot_v4.7.2-stable_mono_win64\Godot_v4.7.2-stable_mono_win64_console.exe"
)
DEFAULT_PROJECT_DIR = Path(__file__).resolve().parent / "godot_project"


def query_nvidia_vram_gib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return round(float(out.splitlines()[0].strip()) / 1024.0, 4)
    except Exception:
        return -1.0


def audit_rgb_pixel_quality(rgb: np.ndarray) -> Dict[str, float]:
    """Audit camera frame pixel quality (anti-blowout invariant from Audit #28)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32)
    clipped_any = np.any(arr >= 255, axis=2)
    dark_px = luma < 12.0
    return {
        "height": int(arr.shape[0]),
        "width": int(arr.shape[1]),
        "clipped_255_pct": round(100.0 * float(np.mean(clipped_any)), 4),
        "dark_lt12_pct": round(100.0 * float(np.mean(dark_px)), 4),
        "luma_mean": round(float(np.mean(luma)), 2),
        "luma_std": round(float(np.std(luma)), 2),
        "luma_min": round(float(np.min(luma)), 2),
        "luma_max": round(float(np.max(luma)), 2),
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError(f"Godot IPC closed early ({len(buf)}/{n} bytes)")
        buf.extend(chunk)
    return bytes(buf)


class GodotDualKernelClient:
    """Manages one local Godot 4.7.2 + Jolt 3D PBR server process and TCP IPC link."""

    def __init__(
        self,
        godot_exe: Path = DEFAULT_GODOT_EXE,
        project_dir: Path = DEFAULT_PROJECT_DIR,
        rendering_driver: str = "vulkan",
        port: Optional[int] = None,
        startup_timeout_s: float = 25.0,
    ):
        self.godot_exe = Path(godot_exe)
        self.project_dir = Path(project_dir)
        self.rendering_driver = str(rendering_driver)
        self.port = int(port) if port is not None else _find_free_port()
        self.startup_timeout_s = float(startup_timeout_s)
        self._proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self.engine_info: Dict = {}
        self.vram_before_launch_gib: float = -1.0
        self.vram_after_launch_gib: float = -1.0

    def start(self) -> Dict:
        if not self.godot_exe.exists():
            raise FileNotFoundError(f"Godot executable not found: {self.godot_exe}")
        self.vram_before_launch_gib = query_nvidia_vram_gib()
        cmd = [
            str(self.godot_exe),
            "--path",
            str(self.project_dir),
            "--windowed",
            "--resolution",
            "320x240",
            "--position",
            "-2400,-2400",
            "--audio-driver",
            "Dummy",
            "--rendering-driver",
            self.rendering_driver,
            "--",
            f"--port={self.port}",
        ]
        self._log_path = self.project_dir / f".godot_bridge_{self.port}.log"
        self._log_fp = open(self._log_path, "w", encoding="utf-8", errors="replace")
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fp,
            stderr=subprocess.STDOUT,
        )
        t0 = time.perf_counter()
        last_err = None
        while time.perf_counter() - t0 < self.startup_timeout_s:
            if self._proc.poll() is not None:
                self._log_fp.flush()
                out = self._log_path.read_text(encoding="utf-8", errors="replace")
                raise RuntimeError(f"Godot exited early rc={self._proc.returncode}:\n{out[-1200:]}")
            try:
                s = socket.create_connection(("127.0.0.1", self.port), timeout=1.0)
                s.settimeout(20.0)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._sock = s
                break
            except OSError as e:
                last_err = e
                time.sleep(0.15)
        if self._sock is None:
            self._log_fp.flush()
            out = self._log_path.read_text(encoding="utf-8", errors="replace")
            self.close()
            raise TimeoutError(
                f"Timed out connecting to Godot bridge on port {self.port}: {last_err}\nLOG:\n{out[-1200:]}"
            )

        self.engine_info, _ = self._rpc({"op": "get_engine_info"})
        self.vram_after_launch_gib = query_nvidia_vram_gib()
        self.engine_info["vram_before_launch_gib"] = self.vram_before_launch_gib
        self.engine_info["vram_after_launch_gib"] = self.vram_after_launch_gib
        self.engine_info["vram_delta_gib"] = round(
            max(0.0, self.vram_after_launch_gib - self.vram_before_launch_gib), 4
        )
        return self.engine_info

    def _rpc(self, payload: Dict) -> Tuple[Dict, Dict[str, np.ndarray]]:
        if self._sock is None:
            raise RuntimeError("GodotDualKernelClient is not connected")
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self._sock.sendall(struct.pack("<I", len(raw)) + raw)

        hdr = _recv_exact(self._sock, 4)
        meta_len = struct.unpack("<I", hdr)[0]
        meta_bytes = _recv_exact(self._sock, meta_len)
        meta = json.loads(meta_bytes.decode("utf-8"))

        cams = meta.get("cams", [])
        shapes = meta.get("cam_shapes", {})
        blob_sizes = meta.get("blob_sizes", [])
        images: Dict[str, np.ndarray] = {}
        for idx, sz in enumerate(blob_sizes):
            b = _recv_exact(self._sock, int(sz))
            if idx < len(cams):
                cname = cams[idx]
                h, w, c = shapes[cname]
                images[cname] = np.frombuffer(b, dtype=np.uint8).reshape((h, w, c)).copy()
        return meta, images

    def configure_scene(
        self,
        light_scale: float = 1.0,
        lighting_preset: str = "daylight",
        jolt_seed: Optional[int] = None,
        poses: Optional[Dict] = None,
        cams: Optional[List[str]] = None,
    ) -> Tuple[Dict, Dict[str, np.ndarray]]:
        req: Dict = {
            "op": "configure_scene",
            "light_scale": float(light_scale),
            "lighting_preset": str(lighting_preset),
            "cams": list(cams) if cams is not None else [],
        }
        if jolt_seed is not None:
            req["jolt_seed"] = int(jolt_seed)
        if poses is not None:
            req["poses"] = poses
        return self._rpc(req)

    def sync_and_render(
        self,
        poses: Dict,
        cams: Optional[List[str]] = None,
        jolt_door_impulse: Optional[float] = None,
        jolt_gate_impulse_mj: Optional[List[float]] = None,
    ) -> Tuple[Dict, Dict[str, np.ndarray]]:
        req: Dict = {
            "op": "sync_and_render",
            "poses": poses,
            "cams": list(cams) if cams is not None else ["top", "side", "persp"],
        }
        if jolt_door_impulse is not None:
            req["jolt_door_impulse"] = float(jolt_door_impulse)
        if jolt_gate_impulse_mj is not None:
            req["jolt_gate_impulse_mj"] = [float(x) for x in jolt_gate_impulse_mj]
        return self._rpc(req)

    def jolt_interact(
        self,
        door_impulse: float = 1.2,
        wait_frames: int = 18,
        cams: Optional[List[str]] = None,
    ) -> Tuple[Dict, Dict[str, np.ndarray]]:
        return self._rpc(
            {
                "op": "jolt_interact",
                "door_impulse": float(door_impulse),
                "wait_frames": int(wait_frames),
                "cams": list(cams) if cams is not None else ["persp"],
            }
        )

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._rpc({"op": "shutdown"})
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._proc is not None:
            try:
                self._proc.wait(timeout=4.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if getattr(self, "_log_fp", None) is not None:
            try:
                self._log_fp.close()
            except Exception:
                pass
            self._log_fp = None
        if getattr(self, "_log_path", None) is not None:
            try:
                self._log_path.unlink(missing_ok=True)
            except Exception:
                pass

    def __enter__(self) -> "GodotDualKernelClient":
        self.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


if __name__ == "__main__":
    from PIL import Image

    out_dir = Path(__file__).resolve().parent / "smoke_frames"
    out_dir.mkdir(parents=True, exist_ok=True)
    with GodotDualKernelClient(rendering_driver="vulkan") as gd:
        print("ENGINE_INFO:", json.dumps(gd.engine_info, indent=2))
        poses = {
            "g_pedestal": {"pos": [0.0, -0.34, 0.26]},
            "g_turret": {"pos": [0.0, -0.34, 0.345]},
            "g_upper_arm": {"pos": [0.0, -0.22, 0.52]},
            "g_forearm": {"pos": [0.0, -0.02, 0.56]},
            "g_wrist": {"pos": [0.0, 0.02, 0.45]},
            "g_palm": {"pos": [0.0, 0.02, 0.39]},
            "g_lpad": {"pos": [-0.042, 0.02, 0.34]},
            "g_rpad": {"pos": [0.042, 0.02, 0.34]},
            "g_puck": {"pos": [-0.14, 0.02, 0.246]},
            "g_decoy_2d": {"pos": [-0.14, 0.16, 0.2205]},
            "g_tray_base": {"pos": [0.16, 0.02, 0.223]},
            "g_tray_rail_n": {"pos": [0.16, 0.110, 0.225]},
            "g_tray_rail_s": {"pos": [0.16, -0.070, 0.225]},
            "g_tray_rail_e": {"pos": [0.250, 0.02, 0.225]},
            "g_tray_rail_w": {"pos": [0.070, 0.02, 0.225]},
            "g_hazard": {"pos": [0.01, 0.08, 0.30]},
        }
        m0, imgs0 = gd.configure_scene(
            light_scale=1.0,
            lighting_preset="daylight",
            jolt_seed=41001,
            poses=poses,
            cams=["top", "side", "persp"],
        )
        print("BEFORE_JOLT:", m0["jolt_state"])
        for cname, arr in imgs0.items():
            q = audit_rgb_pixel_quality(arr)
            print(f"QUALITY_{cname}_daylight:", q)
            Image.fromarray(arr).save(out_dir / f"smoke_{cname}_daylight.png")

        t0 = time.perf_counter()
        m1, imgs1 = gd.jolt_interact(door_impulse=1.8, wait_frames=24, cams=["persp"])
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(f"AFTER_JOLT ({dt_ms:.1f} ms):", m1["jolt_state"])
        Image.fromarray(imgs1["persp"]).save(out_dir / "smoke_persp_jolt_after.png")

        # Benchmark 20 sync_and_render calls for FPS
        t_bench = time.perf_counter()
        for k in range(20):
            poses["g_hazard"]["pos"] = [0.01 + 0.005 * k, 0.08, 0.30]
            gd.sync_and_render(poses, cams=["top", "side", "persp"])
        fps = 20.0 / (time.perf_counter() - t_bench)
        print(f"3-CAM PBR SYNC_AND_RENDER FPS: {fps:.1f} Hz | VRAM_NOW: {query_nvidia_vram_gib()} GiB")
