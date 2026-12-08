"""
hardware.py — Hardware Inspection, CUDA Device Selection & Memory Management

Monitors CPU cores, system RAM, NVIDIA GPU model, VRAM utilization, and
PyTorch CUDA availability so SpaceDrive 2.0 operates safely within 6 GB VRAM
and 12-16 GB system RAM constraints.
"""

from dataclasses import asdict, dataclass
import gc
import os
import platform
import subprocess
from typing import Any, Dict, Optional


@dataclass
class HardwareSnapshot:
    """Point-in-time snapshot of system CPU, RAM, and GPU/CUDA state."""

    os_name: str
    python_version: str
    cpu_count: int
    ram_total_gb: float
    ram_available_gb: float
    ram_used_pct: float
    cuda_available: bool
    torch_version: str
    gpu_name: str
    vram_total_mb: float
    vram_used_mb: float
    vram_free_mb: float
    driver_version: str
    fp16_supported: bool
    recommended_device: str

    def to_dict(self) -> Dict[str, Any]:
        """Serializes snapshot to dictionary."""
        return asdict(self)


def _query_nvidia_smi() -> Optional[Dict[str, Any]]:
    """Queries nvidia-smi for GPU name, memory, and driver version."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 5:
            return None
        return {
            "gpu_name": parts[0],
            "vram_total_mb": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "vram_free_mb": float(parts[3]),
            "driver_version": parts[4],
        }
    except Exception:
        return None


def _query_ram_gb() -> tuple[float, float, float]:
    """Returns (total_gb, available_gb, used_pct) using psutil if installed."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return (
            round(vm.total / (1024**3), 2),
            round(vm.available / (1024**3), 2),
            round(float(vm.percent), 1),
        )
    except Exception:
        return (0.0, 0.0, 0.0)


def select_device(prefer_gpu: bool = True) -> str:
    """
    Returns 'cuda:0' when CUDA-enabled PyTorch is available and prefer_gpu is True,
    otherwise falls back cleanly to 'cpu'.
    """
    if not prefer_gpu:
        return "cpu"
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def get_hardware_snapshot() -> HardwareSnapshot:
    """Collects CPU, RAM, PyTorch CUDA, and nvidia-smi GPU telemetry."""
    ram_total, ram_avail, ram_pct = _query_ram_gb()
    smi = _query_nvidia_smi()

    cuda_available = False
    torch_version = "not installed"
    fp16_supported = False
    gpu_name = smi["gpu_name"] if smi else "None detected"
    vram_total = smi["vram_total_mb"] if smi else 0.0
    vram_used = smi["vram_used_mb"] if smi else 0.0
    vram_free = smi["vram_free_mb"] if smi else 0.0
    driver_ver = smi["driver_version"] if smi else "N/A"

    try:
        import torch

        torch_version = f"{torch.__version__}"
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            props = torch.cuda.get_device_properties(0)
            gpu_name = props.name
            vram_total = round(props.total_memory / (1024**2), 1)
            # Compute capability >= 7.0 supports fast Tensor Core FP16
            fp16_supported = props.major >= 7
            if smi is None:
                vram_used = round(torch.cuda.memory_allocated(0) / (1024**2), 1)
                vram_free = round(max(0.0, vram_total - vram_used), 1)
    except Exception:
        pass

    return HardwareSnapshot(
        os_name=platform.platform(),
        python_version=platform.python_version(),
        cpu_count=os.cpu_count() or 1,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        ram_used_pct=ram_pct,
        cuda_available=cuda_available,
        torch_version=torch_version,
        gpu_name=gpu_name,
        vram_total_mb=vram_total,
        vram_used_mb=vram_used,
        vram_free_mb=vram_free,
        driver_version=driver_ver,
        fp16_supported=fp16_supported,
        recommended_device="cuda:0" if cuda_available else "cpu",
    )


def release_gpu_memory() -> None:
    """Triggers Python garbage collection and clears PyTorch CUDA cache if available."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
