"""Architecture-dispatched native backends for the gtree two-block split engine.

Supported targets:
  - cpu:   Native C++20 SIMD engine (NEON on ARM64 / Apple Silicon, AVX2+F16C on x86_64)
  - cuda:  Arch-dispatched CUDA C++ kernels (sm_80 Ampere, sm_89 Ada; extensible to sm_90/sm_100)
"""

from __future__ import annotations

import platform
import torch


def detect_arch(device: torch.device | str | None = None) -> str:
    """Returns the canonical architecture profile name for the given device (or current host)."""
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(dev.index or 0)
            sm = f"sm_{major}{minor}"
            if sm in ("sm_80", "sm_89", "sm_90", "sm_100"):
                return sm
            if major >= 10:
                return "sm_100"
            if major == 9:
                return "sm_90"
            if major == 8 and minor >= 9:
                return "sm_89"
            return "sm_80"
    mach = platform.machine().lower()
    if mach in ("arm64", "aarch64"):
        return "cpu_m4"
    return "cpu_x86"


__all__ = ["detect_arch"]
