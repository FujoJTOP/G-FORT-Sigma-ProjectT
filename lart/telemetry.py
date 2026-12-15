"""Real-time full-hardware telemetry for RTX 4080 + Ryzen 9 7945HX + DDR5 + Dual NVMe."""
from __future__ import annotations
import time
from dataclasses import dataclass, asdict
from typing import Dict, Any
import psutil

try:
    import pynvml
    pynvml.nvmlInit()
    _NVML_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
    _HAS_NVML = True
except Exception:
    _NVML_HANDLE = None
    _HAS_NVML = False


@dataclass
class HardwareSnapshot:
    timestamp: float
    gpu_vram_used_mib: float
    gpu_vram_total_mib: float
    gpu_util_pct: float
    gpu_power_w: float
    gpu_temp_c: float
    cpu_util_pct: float
    ram_used_gib: float
    ram_total_gib: float
    nvme_read_mb: float
    nvme_write_mb: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HardwareTelemetry:
    def __init__(self) -> None:
        io = psutil.disk_io_counters()
        self._io_read_base = io.read_bytes if io else 0
        self._io_write_base = io.write_bytes if io else 0

    def snapshot(self) -> HardwareSnapshot:
        vram_used = vram_total = gpu_util = gpu_power = gpu_temp = 0.0
        if _HAS_NVML and _NVML_HANDLE is not None:
            try:
                mem = pynvml.nvmlDeviceGetMemoryInfo(_NVML_HANDLE)
                vram_used = mem.used / (1024 ** 2)
                vram_total = mem.total / (1024 ** 2)
                util = pynvml.nvmlDeviceGetUtilizationRates(_NVML_HANDLE)
                gpu_util = float(util.gpu)
                gpu_power = pynvml.nvmlDeviceGetPowerUsage(_NVML_HANDLE) / 1000.0
                gpu_temp = float(
                    pynvml.nvmlDeviceGetTemperature(
                        _NVML_HANDLE, pynvml.NVML_TEMPERATURE_GPU
                    )
                )
            except Exception:
                pass

        vm = psutil.virtual_memory()
        io = psutil.disk_io_counters()
        read_mb = ((io.read_bytes - self._io_read_base) / (1024 ** 2)) if io else 0.0
        write_mb = ((io.write_bytes - self._io_write_base) / (1024 ** 2)) if io else 0.0

        return HardwareSnapshot(
            timestamp=time.time(),
            gpu_vram_used_mib=round(vram_used, 1),
            gpu_vram_total_mib=round(vram_total, 1),
            gpu_util_pct=round(gpu_util, 1),
            gpu_power_w=round(gpu_power, 1),
            gpu_temp_c=round(gpu_temp, 1),
            cpu_util_pct=round(psutil.cpu_percent(interval=None), 1),
            ram_used_gib=round(vm.used / (1024 ** 3), 2),
            ram_total_gib=round(vm.total / (1024 ** 3), 2),
            nvme_read_mb=round(read_mb, 2),
            nvme_write_mb=round(write_mb, 2),
        )

    def thermal_guard(self, max_temp_c: float = 84.0, cooldown_s: float = 3.0) -> bool:
        """Throttle briefly if laptop GPU exceeds thermal safety cap."""
        snap = self.snapshot()
        if snap.gpu_temp_c >= max_temp_c:
            time.sleep(cooldown_s)
            return True
        return False
