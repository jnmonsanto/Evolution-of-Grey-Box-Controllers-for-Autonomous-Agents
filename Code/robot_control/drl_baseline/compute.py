"""Pair a physical Isaac card with PyTorch, without importing Torch before Kit."""

import os
import subprocess


def select_device(gpu, requested):
    """Resolve the policy device before importing Isaac or opening any CUDA context."""
    if gpu < 0:
        raise ValueError("Expected a nonnegative Isaac GPU index")
    if requested == "cpu":
        return "cpu"
    target = f"cuda:{gpu}"
    if requested not in ("cuda", target):
        raise ValueError(f"Use --device cuda (or {target}) for Isaac GPU {gpu}, or explicit cpu")
    if "CUDA_VISIBLE_DEVICES" in os.environ or os.environ.get("NVIDIA_VISIBLE_DEVICES", "all") != "all":
        raise ValueError("Physical GPU selection requires unmodified device visibility")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    return target


def check_cuda(device):
    """Check the device actually exposed by the simulator's Python runtime."""
    if device == "cpu":
        return
    import torch

    target = torch.device(device)
    if target.type != "cuda" or target.index is None or not torch.cuda.is_available():
        raise RuntimeError(f"PPO requires {device}. CUDA is unavailable or missing an index.")
    properties = torch.cuda.get_device_properties(target)
    expected = subprocess.check_output(
        ["nvidia-smi", "-i", str(target.index), "--query-gpu=uuid", "--format=csv,noheader"],
        text=True, timeout=15).strip()
    if (not expected.startswith("GPU-") or
            str(properties.uuid).removeprefix("GPU-").lower() != expected[4:].lower()):
        raise RuntimeError(f"PyTorch {device} does not match the physical GPU {expected}")
    print(f"Verified CUDA device {device} · {properties.name} · {expected}", flush=True)


def check_policy(model, device):
    """Reject silent CPU fallback and any parameters on a different GPU."""
    if str(model.device) != device or any(str(p.device) != device for p in model.policy.parameters()):
        raise RuntimeError(f"PPO parameters must be on {device}, model device is {model.device}")
    print(f"Verified PPO policy on {device}", flush=True)
