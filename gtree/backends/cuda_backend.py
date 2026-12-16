"""Arch-dispatched CUDA C++ backend loader & wrappers for gtree (gtree.backends.cuda_backend).

Compiles `gtree/csrc/cuda/{gtree_cuda_ext.cpp, sm80/kernels_sm80.cu, sm89/kernels_sm89.cu}` on
first use via `torch.utils.cpp_extension.load` and dispatches at runtime by GPU compute capability
(sm_80 Ampere vs sm_89 Ada; overrideable via `GTREE_FORCE_SM=80|89`).

Also provides `export_ptx(arch, out_dir)` to compile standalone clean `.ptx` files for TensorLean
formal verification (`gtree/verify/`).
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import torch

from ..budget import RowBudget, clamp_up_ste
from ..leaf_store import LeafPageView
from ..split_engine import PackedTreeMeta, SummaryState, TraversalPlan, block1_traverse_ref

_CSRC_DIR = Path(__file__).resolve().parents[1] / "csrc"
_CUDA_DIR = _CSRC_DIR / "cuda"
_EXT = None
_LAST_COUNTERS: dict[str, dict] = {}
_OPTIN_SMEM_CACHE: dict[int, int] = {}


def _dev_index(dev: torch.device | int) -> int:
    if isinstance(dev, int):
        return dev
    if dev.index is not None:
        return int(dev.index)
    return int(torch.cuda.current_device())


def _get_cached_meta_tensors(
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cache = getattr(meta, "_cuda_tensor_cache", None)
    if cache is None:
        cache = {}
        setattr(meta, "_cuda_tensor_cache", cache)
    didx = _dev_index(dev)
    static_pair = cache.get(("static", didx))
    if static_pair is None:
        off_t = torch.tensor(meta.level_offsets, dtype=torch.int32, device=dev)
        sz_t = torch.tensor(meta.level_sizes, dtype=torch.int32, device=dev)
        static_pair = (off_t, sz_t)
        cache[("static", didx)] = static_pair
    bm_key = ("beams", didx, beams)
    bm_t = cache.get(bm_key)
    if bm_t is None:
        bm_t = torch.tensor(beams, dtype=torch.int32, device=dev)
        cache[bm_key] = bm_t
    return static_pair[0], static_pair[1], bm_t


def _prep_query_tensor(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    if t.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        t = t.float()
    return t if t.is_contiguous() else t.contiguous()


def _prep_f32_tensor(t: torch.Tensor) -> torch.Tensor:
    t = t.detach()
    if t.dtype != torch.float32:
        t = t.float()
    return t if t.is_contiguous() else t.contiguous()


def _prep_typed_tensor(t: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    if t.dtype != dtype:
        t = t.to(dtype)
    return t if t.is_contiguous() else t.contiguous()


def cuda_available() -> bool:
    """True when PyTorch sees a CUDA device and nvcc is available for JIT compilation."""
    return torch.cuda.is_available() and (shutil.which("nvcc") is not None or _EXT is not None)


def last_cuda_counters() -> dict[str, dict]:
    return {k: dict(v) for k, v in _LAST_COUNTERS.items()}


def _cuda_toolkit_version() -> tuple[int, int]:
    """Returns (major, minor) CUDA toolkit version from nvcc, falling back to torch.version.cuda."""
    nvcc = shutil.which("nvcc")
    if nvcc is not None:
        try:
            res = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                m = re.search(r"release\s+(\d+)\.(\d+)", res.stdout)
                if m:
                    return int(m.group(1)), int(m.group(2))
        except Exception:
            pass
    ver = getattr(torch.version, "cuda", None)
    if ver:
        parts = str(ver).split(".")
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return int(parts[0]), int(parts[1])
    return (0, 0)


def load_cuda_ext(verbose: bool = False):
    """JIT-compiles and caches the sm_80/sm_89 CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("split_cuda backend requires a CUDA GPU")

    from torch.utils.cpp_extension import load

    build_dir = _CUDA_DIR / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        str(_CUDA_DIR / "gtree_cuda_ext.cpp"),
        str(_CUDA_DIR / "sm80" / "kernels_sm80.cu"),
        str(_CUDA_DIR / "sm89" / "kernels_sm89.cu"),
    ]
    major, minor = _cuda_toolkit_version()
    extra_cuda_cflags = [
        "-O3",
        "-std=c++17",
        "-lineinfo",
        "-gencode=arch=compute_80,code=sm_80",
    ]
    if os.environ.get("GTREE_CUDA_FAST_MATH", "0").strip() == "1":
        extra_cuda_cflags.append("--use_fast_math")
    if (major, minor) >= (11, 8) or (major, minor) == (0, 0):
        extra_cuda_cflags.append("-gencode=arch=compute_89,code=[sm_89,compute_89]")
    else:
        extra_cuda_cflags.append("-gencode=arch=compute_80,code=compute_80")
    if (major, minor) >= (12, 0):
        extra_cuda_cflags.append("-gencode=arch=compute_90,code=[sm_90,compute_90]")
    _EXT = load(
        name="gtree_cuda_ext",
        sources=sources,
        extra_include_paths=[str(_CSRC_DIR / "common"), str(_CUDA_DIR)],
        extra_cflags=["-O3"],
        extra_cuda_cflags=extra_cuda_cflags,
        build_directory=str(build_dir),
        verbose=verbose,
    )
    return _EXT


def export_ptx(arch: str = "sm_89", out_dir: str | Path | None = None) -> Path:
    """Compiles the selected architecture's kernels to clean PTX for TensorLean verification."""
    if arch not in ("sm_80", "sm_89"):
        raise ValueError(f"Unsupported arch {arch!r}; expected 'sm_80' or 'sm_89'")
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found in PATH; run on a CUDA host to compile PTX for TensorLean")
    sub = "sm80" if arch == "sm_80" else "sm89"
    src = _CUDA_DIR / sub / f"kernels_{sub}.cu"
    out_root = Path(out_dir) if out_dir is not None else (_CUDA_DIR / "ptx")
    out_root.mkdir(parents=True, exist_ok=True)
    ptx_path = out_root / f"gtree_kernels_{sub}.ptx"
    cmd = [
        nvcc,
        "-ptx",
        "-O3",
        "-std=c++17",
        f"-arch={arch}",
        "-DGTREE_TENSORLEAN_SPEC=1",
        f"-I{_CSRC_DIR / 'common'}",
        f"-I{_CUDA_DIR}",
        str(src),
        "-o",
        str(ptx_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"nvcc PTX compilation failed:\nCMD: {' '.join(cmd)}\n{res.stderr}")
    return ptx_path


def _force_sm_flag() -> int:
    val = os.environ.get("GTREE_FORCE_SM", "0").strip()
    return int(val) if val in ("80", "89") else 0


def _max_optin_smem_bytes(dev: torch.device | int) -> int:
    didx = _dev_index(dev)
    cached = _OPTIN_SMEM_CACHE.get(didx)
    if cached is not None:
        return cached
    props = torch.cuda.get_device_properties(dev)
    optin = getattr(props, "shared_memory_per_block_optin", 0)
    if optin and int(optin) > 0:
        res = int(optin)
    else:
        sm = props.major * 10 + props.minor
        if sm >= 90:
            res = 227 * 1024
        elif sm == 80:
            res = 163 * 1024
        elif sm in (86, 87, 89):
            res = 99 * 1024
        else:
            res = int(getattr(props, "shared_memory_per_block", 48 * 1024))
    _OPTIN_SMEM_CACHE[didx] = res
    return res


def cuda_traverse_fits_smem(dev: torch.device | int, meta: PackedTreeMeta, beams: tuple[int, ...]) -> bool:
    """True when at least 1 warp per CTA fits in the device's opt-in dynamic shared memory."""
    cands_per_lv = [meta.level_sizes[0]] + [beams[i] * meta.fanout for i in range(meta.depth - 1)]
    max_k = max(cands_per_lv)
    max_b = max(beams)
    flags_bytes = (max_k * 4 + 15) & ~15
    warp_bytes = (4 * max_k + 2 * max_b) * 4 + flags_bytes
    return warp_bytes <= _max_optin_smem_bytes(dev)


def _ensure_inner_contig_3d(t: torch.Tensor) -> torch.Tensor:
    """Returns t without copying when its inner (N, D) dims are contiguous and head stride is valid."""
    if t.dim() == 3:
        h, n, d = t.shape
        s0, s1, s2 = t.stride()
        if s2 == 1 and (n <= 1 or s1 == d) and (h <= 1 or s0 > 0):
            return t
    return t.contiguous()


def _ensure_inner_contig_4d(t: torch.Tensor | None) -> torch.Tensor | None:
    """Returns t without copying when its inner (P, leaf, D) dims are contiguous and head stride is valid."""
    if t is None:
        return None
    if t.dim() == 4:
        h, p, l, d = t.shape
        s0, s1, s2, s3 = t.stride()
        if s3 == 1 and (l <= 1 or s2 == d) and (p <= 1 or s1 == l * d) and (h <= 1 or s0 > 0):
            return t
    return t.contiguous()


def cuda_traverse(
    qh: torch.Tensor,
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
    scale: float,
    keep_sets: bool = False,
    budget: RowBudget | None = None,
    qlogit: torch.Tensor | None = None,
    jensen_select: bool = False,
    jensen_logits: bool = False,
) -> TraversalPlan:
    """Runs Block 1 (sublinear tree traversal) on the arch-dispatched CUDA kernel."""
    if not cuda_traverse_fits_smem(qh.device, meta, beams):
        return block1_traverse_ref(
            qh, meta, beams, scale, keep_sets=keep_sets, budget=budget,
            qlogit=qlogit, jensen_select=jensen_select, jensen_logits=jensen_logits,
        )
    ext = load_cuda_ext()
    dev = qh.device
    b_leaf = beams[-1]

    qf = _prep_query_tensor(qh)
    ql = None if qlogit is None else _prep_query_tensor(qlogit)

    budget_kind = 0
    mass_p = 1.0
    k_hard_t = None
    tokens = None
    if budget is not None:
        if budget.mass is not None:
            budget_kind = 1
            mass_p = float(budget.mass)
        elif budget.k_real is not None:
            budget_kind = 2
            k_soft = budget.k_real.detach().clamp(1.0, float(b_leaf))
            k_hard_t = _prep_typed_tensor(torch.round(k_soft), torch.int32)
        if budget.pen_k is not None:
            tokens = clamp_up_ste(budget.pen_k.clamp(min=1.0), float(b_leaf)) * meta.leaf_size

    cands_per_lv = [meta.level_sizes[0]] + [beams[i] * meta.fanout for i in range(meta.depth - 1)]
    max_k = max(cands_per_lv)
    max_b = max(beams)
    t_sum = sum(cands_per_lv)
    t_sets = sum(beams)

    off_t, sz_t, bm_t = _get_cached_meta_tensors(meta, beams, dev)

    (
        out_leaf_ids,
        out_leaf_act,
        out_sum_gids,
        out_sum_logits,
        out_sum_valid,
        out_sum_m,
        out_sum_l,
        out_sum_o,
        out_scored,
        out_expected,
        out_sets_flat,
        meta_stats,
    ) = ext.traverse(
        qf,
        ql,
        meta.mean_k,
        meta.mean_v,
        meta.count,
        meta.log_cnt,
        meta.radius,
        meta.var_k,
        off_t,
        sz_t,
        bm_t,
        meta.fanout,
        meta.leaf_size,
        float(scale),
        budget_kind,
        mass_p,
        k_hard_t,
        bool(jensen_select),
        bool(jensen_logits),
        bool(keep_sets),
        max_k,
        max_b,
        t_sum,
        t_sets,
        b_leaf,
        _force_sm_flag(),
    )

    sm_used, warps_used, smem_bytes = [int(x) for x in meta_stats.tolist()]
    _LAST_COUNTERS["traverse"] = {
        "sm": f"sm_{sm_used}",
        "warps_launched": warps_used,
        "smem_bytes_per_block": smem_bytes,
    }

    sets = None
    if keep_sets and out_sets_flat.numel() > 0:
        sets = []
        off = 0
        for b in beams:
            sets.append(out_sets_flat[..., off : off + b].to(torch.long))
            off += b

    return TraversalPlan(
        leaf_ids=out_leaf_ids,
        leaf_active=out_leaf_act.bool() if budget_kind != 0 else None,
        leaf_bias=None,
        sum_gids=out_sum_gids,
        sum_logits=out_sum_logits,
        sum_valid=out_sum_valid.bool(),
        summary_state=SummaryState(m=out_sum_m, l=out_sum_l, o=out_sum_o),
        scored=out_scored,
        sets=sets,
        expected=out_expected if budget_kind != 0 else None,
        tokens=tokens,
        sum_needs_autograd=False,
    )


def cuda_leaf_worker_fwd(
    ql: torch.Tensor,
    page_view: LeafPageView,
    leaf_ids: torch.Tensor,
    leaf_active: torch.Tensor | None,
    leaf_bias: torch.Tensor | None,
    summary_state: SummaryState,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs Block 2 Forward (tiled online softmax over leaves + LSE merge) on CUDA."""
    ext = load_cuda_ext()
    qf = _prep_query_tensor(ql)
    raw_kp = page_view.keys_pages if (page_view.is_contiguous_pages and page_view.keys_pages is not None) else None
    raw_vp = page_view.values_pages if (page_view.is_contiguous_pages and page_view.values_pages is not None) else None
    kp = _ensure_inner_contig_4d(raw_kp)
    vp = _ensure_inner_contig_4d(raw_vp)
    n_full = int(kp.shape[1]) if kp is not None else 0
    kf = _ensure_inner_contig_3d(page_view.keys_flat)
    vf = _ensure_inner_contig_3d(page_view.values_flat)
    pt = _prep_typed_tensor(page_view.page_table, torch.int32) if page_view.page_table is not None else None
    act = _prep_typed_tensor(leaf_active, torch.uint8) if leaf_active is not None else None
    lb = _prep_f32_tensor(leaf_bias) if leaf_bias is not None else None
    tok_t = page_view.tok if page_view.tok.is_contiguous() else page_view.tok.contiguous()
    lids_t = _prep_typed_tensor(leaf_ids, torch.int32)

    out, out_lse, stats = ext.leaf_fwd(
        qf,
        kp,
        vp,
        kf,
        vf,
        tok_t,
        pt,
        n_full,
        page_view.leaf_size,
        lids_t,
        act,
        lb,
        _prep_f32_tensor(summary_state.m),
        _prep_f32_tensor(summary_state.l),
        _prep_f32_tensor(summary_state.o),
        float(scale),
        _force_sm_flag(),
    )
    sm_used, warps_used, leaves_read = [int(x) for x in stats.tolist()]
    _LAST_COUNTERS["leaf_fwd"] = {
        "sm": f"sm_{sm_used}",
        "warps_launched": warps_used,
        "leaves_read": leaves_read,
    }
    return out, out_lse


def cuda_leaf_worker_bwd(
    d_out: torch.Tensor | None,
    d_lse: torch.Tensor | None,
    ql: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    page_view: LeafPageView,
    meta: PackedTreeMeta,
    leaf_ids: torch.Tensor,
    leaf_active: torch.Tensor | None,
    leaf_bias: torch.Tensor | None,
    sum_gids: torch.Tensor,
    sum_logits: torch.Tensor,
    sum_valid: torch.Tensor,
    scale: float,
    need_d_leaf_bias: bool,
    need_d_sum_logits: bool,
    jensen_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Runs Block 2 Backward (recomputed online softmax -> dQ, d_leaf_bias, d_sum_logits) on CUDA."""
    ext = load_cuda_ext()
    dev = ql.device
    raw_kp = page_view.keys_pages if (page_view.is_contiguous_pages and page_view.keys_pages is not None) else None
    raw_vp = page_view.values_pages if (page_view.is_contiguous_pages and page_view.values_pages is not None) else None
    kp = _ensure_inner_contig_4d(raw_kp)
    vp = _ensure_inner_contig_4d(raw_vp)
    n_full = int(kp.shape[1]) if kp is not None else 0
    kf = _ensure_inner_contig_3d(page_view.keys_flat)
    vf = _ensure_inner_contig_3d(page_view.values_flat)
    pt = _prep_typed_tensor(page_view.page_table, torch.int32) if page_view.page_table is not None else None
    act = _prep_typed_tensor(leaf_active, torch.uint8) if leaf_active is not None else None
    lb = _prep_f32_tensor(leaf_bias) if leaf_bias is not None else None
    do_f = torch.zeros_like(out, dtype=torch.float32) if d_out is None else _prep_f32_tensor(d_out)
    dlse = _prep_f32_tensor(d_lse) if d_lse is not None else None
    tok_t = page_view.tok if page_view.tok.is_contiguous() else page_view.tok.contiguous()

    off_t, sz_t, bm_t = _get_cached_meta_tensors(meta, (1,) * meta.depth, dev)

    out_dq, out_dlb, out_dsl = ext.leaf_bwd(
        do_f,
        dlse,
        _prep_query_tensor(ql),
        _prep_f32_tensor(out),
        _prep_f32_tensor(lse),
        kp,
        vp,
        kf,
        vf,
        tok_t,
        pt,
        n_full,
        page_view.leaf_size,
        meta.mean_k,
        meta.mean_v,
        meta.count,
        meta.log_cnt,
        meta.radius,
        meta.var_k,
        off_t,
        sz_t,
        bm_t,
        meta.fanout,
        _prep_typed_tensor(leaf_ids, torch.int32),
        act,
        lb,
        _prep_typed_tensor(sum_gids, torch.int32),
        _prep_f32_tensor(sum_logits),
        _prep_typed_tensor(sum_valid, torch.uint8),
        float(scale),
        bool(need_d_leaf_bias),
        bool(need_d_sum_logits),
        bool(jensen_logits),
        _force_sm_flag(),
    )
    return (
        out_dq.to(ql.dtype),
        out_dlb if need_d_leaf_bias else None,
        out_dsl if need_d_sum_logits else None,
    )
