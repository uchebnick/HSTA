"""Native C++20 SIMD CPU backend loader & wrappers for gtree (gtree.backends.cpu_backend).

Compiles `gtree/csrc/cpu/gtree_cpu_{traverse,worker}.cpp` into a cached shared library on first use
using the host C++20 compiler (Apple Clang with ARM64 NEON+FP16 on macOS, GCC/Clang with AVX2+F16C
on Linux x86_64) and invokes the C ABI directly via ctypes with zero tensor copies.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from ..budget import RowBudget, clamp_up_ste
from ..leaf_store import LeafPageView
from ..split_engine import PackedTreeMeta, SummaryState, TraversalPlan

_CSRC_DIR = Path(__file__).resolve().parents[1] / "csrc"
_CPU_DIR = _CSRC_DIR / "cpu"
_COMMON_DIR = _CSRC_DIR / "common"
_BUILD_DIR = _CPU_DIR / "build"

_LIB: ctypes.CDLL | None = None
_LAST_COUNTERS: dict[str, dict] = {}


class _C_GTreeKernelCounters(ctypes.Structure):
    _fields_ = [
        ("queries_processed", ctypes.c_int64),
        ("candidates_scored", ctypes.c_int64),
        ("leaves_read", ctypes.c_int64),
        ("tokens_read", ctypes.c_int64),
        ("bytes_meta_read", ctypes.c_int64),
        ("bytes_leaf_read", ctypes.c_int64),
        ("threads_or_warps_used", ctypes.c_int32),
        ("smem_bytes_per_block", ctypes.c_int32),
    ]


class _C_GTreeMetaDesc(ctypes.Structure):
    _fields_ = [
        ("mean_k", ctypes.c_void_p),
        ("mean_v", ctypes.c_void_p),
        ("count", ctypes.c_void_p),
        ("log_cnt", ctypes.c_void_p),
        ("radius", ctypes.c_void_p),
        ("var_k", ctypes.c_void_p),
        ("level_offsets", ctypes.c_void_p),
        ("level_sizes", ctypes.c_void_p),
        ("beams", ctypes.c_void_p),
        ("H", ctypes.c_int32),
        ("M_all", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("Dv", ctypes.c_int32),
        ("depth", ctypes.c_int32),
        ("fanout", ctypes.c_int32),
        ("leaf_size", ctypes.c_int32),
    ]


class _C_GTreeLeafPageDesc(ctypes.Structure):
    _fields_ = [
        ("keys_pages", ctypes.c_void_p),
        ("values_pages", ctypes.c_void_p),
        ("keys_flat", ctypes.c_void_p),
        ("values_flat", ctypes.c_void_p),
        ("tok", ctypes.c_void_p),
        ("page_table", ctypes.c_void_p),
        ("H", ctypes.c_int32),
        ("N", ctypes.c_int32),
        ("L", ctypes.c_int32),
        ("n_full_pages", ctypes.c_int32),
        ("leaf_size", ctypes.c_int32),
        ("D", ctypes.c_int32),
        ("Dv", ctypes.c_int32),
        ("key_dtype", ctypes.c_int32),
        ("val_dtype", ctypes.c_int32),
        ("has_page_table", ctypes.c_int32),
        ("k_pages_head_stride", ctypes.c_int64),
        ("v_pages_head_stride", ctypes.c_int64),
        ("k_flat_head_stride", ctypes.c_int64),
        ("v_flat_head_stride", ctypes.c_int64),
    ]


def _torch_dtype_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.float16:
        return 1
    if dt == torch.bfloat16:
        return 2
    raise ValueError(f"Unsupported KV dtype for CPU backend: {dt}")


def _source_digest() -> str:
    h = hashlib.sha256()
    for p in (
        _COMMON_DIR / "gtree_types.h",
        _CPU_DIR / "gtree_cpu_simd.h",
        _CPU_DIR / "gtree_cpu_traverse.cpp",
        _CPU_DIR / "gtree_cpu_worker.cpp",
    ):
        h.update(p.read_bytes())
    h.update(platform.machine().encode())
    h.update(sys.platform.encode())
    return h.hexdigest()[:12]


def load_cpu_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compiles (if needed) and loads the native C++20 SIMD CPU engine library."""
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB

    _BUILD_DIR.mkdir(parents=True, exist_ok=True)
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    digest = _source_digest()
    lib_path = _BUILD_DIR / f"libgtree_cpu_{digest}{ext}"

    if force_rebuild or not lib_path.exists():
        cxx = os.environ.get("CXX") or shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
        if cxx is None:
            raise RuntimeError("No C++ compiler found (clang++/g++/c++) for gtree CPU backend")

        srcs = [
            str(_CPU_DIR / "gtree_cpu_traverse.cpp"),
            str(_CPU_DIR / "gtree_cpu_worker.cpp"),
        ]
        flags = [
            cxx,
            "-O3",
            "-std=c++20",
            "-fno-math-errno",
            "-ffp-contract=fast",
            "-fPIC",
            f"-I{_COMMON_DIR}",
            f"-I{_CPU_DIR}",
        ]
        mach = platform.machine().lower()
        if sys.platform == "darwin":
            flags += ["-dynamiclib"]
            if mach in ("arm64", "aarch64"):
                flags += ["-mcpu=apple-m1", "-march=armv8.4-a+fp16"]
        else:
            flags += ["-shared", "-pthread"]
            if mach in ("x86_64", "amd64"):
                flags += ["-march=native", "-mfma", "-mf16c"]
            elif mach in ("aarch64", "arm64"):
                flags += ["-march=armv8.2-a+fp16"]

        tmp_path = lib_path.with_suffix(f".tmp.{os.getpid()}{ext}")
        cmd = flags + srcs + ["-o", str(tmp_path)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            if tmp_path.exists():
                tmp_path.unlink()
            raise RuntimeError(f"Failed to compile gtree CPU backend:\nCMD: {' '.join(cmd)}\n{res.stderr}")
        os.replace(tmp_path, lib_path)

    lib = ctypes.CDLL(str(lib_path))
    lib.gtree_cpu_traverse_f32.argtypes = [
        ctypes.c_void_p,  # qh
        ctypes.c_void_p,  # qlogit
        ctypes.POINTER(_C_GTreeMetaDesc),
        ctypes.c_int32,   # C
        ctypes.c_float,   # scale
        ctypes.c_int32,   # budget_kind
        ctypes.c_float,   # mass_p
        ctypes.c_void_p,  # k_hard
        ctypes.c_int32,   # jensen_sel
        ctypes.c_int32,   # jensen_log
        ctypes.c_int32,   # max_threads
        ctypes.c_void_p,  # out_leaf_ids
        ctypes.c_void_p,  # out_leaf_act
        ctypes.c_void_p,  # out_sum_gids
        ctypes.c_void_p,  # out_sum_logits
        ctypes.c_void_p,  # out_sum_valid
        ctypes.c_void_p,  # out_sum_m
        ctypes.c_void_p,  # out_sum_l
        ctypes.c_void_p,  # out_sum_o
        ctypes.c_void_p,  # out_scored
        ctypes.c_void_p,  # out_expected
        ctypes.c_void_p,  # out_sets
        ctypes.POINTER(_C_GTreeKernelCounters),
    ]
    lib.gtree_cpu_traverse_f32.restype = None

    lib.gtree_cpu_leaf_fwd_f32.argtypes = [
        ctypes.c_void_p,  # ql
        ctypes.POINTER(_C_GTreeLeafPageDesc),
        ctypes.c_void_p,  # leaf_ids
        ctypes.c_void_p,  # leaf_active
        ctypes.c_void_p,  # leaf_bias
        ctypes.c_void_p,  # sum_m
        ctypes.c_void_p,  # sum_l
        ctypes.c_void_p,  # sum_o
        ctypes.c_int32,   # C
        ctypes.c_int32,   # B
        ctypes.c_float,   # scale
        ctypes.c_int32,   # max_threads
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # out_lse
        ctypes.POINTER(_C_GTreeKernelCounters),
    ]
    lib.gtree_cpu_leaf_fwd_f32.restype = None

    lib.gtree_cpu_leaf_bwd_f32.argtypes = [
        ctypes.c_void_p,  # d_out
        ctypes.c_void_p,  # d_lse
        ctypes.c_void_p,  # ql
        ctypes.c_void_p,  # out
        ctypes.c_void_p,  # lse
        ctypes.POINTER(_C_GTreeLeafPageDesc),
        ctypes.POINTER(_C_GTreeMetaDesc),
        ctypes.c_void_p,  # leaf_ids
        ctypes.c_void_p,  # leaf_active
        ctypes.c_void_p,  # leaf_bias
        ctypes.c_void_p,  # sum_gids
        ctypes.c_void_p,  # sum_logits
        ctypes.c_void_p,  # sum_valid
        ctypes.c_int32,   # C
        ctypes.c_int32,   # B
        ctypes.c_int32,   # T_sum
        ctypes.c_float,   # scale
        ctypes.c_int32,   # need_d_leaf_bias
        ctypes.c_int32,   # need_d_sum_logits
        ctypes.c_int32,   # jensen_logits
        ctypes.c_int32,   # max_threads
        ctypes.c_void_p,  # out_d_ql
        ctypes.c_void_p,  # out_d_leaf_bias
        ctypes.c_void_p,  # out_d_sum_logits
    ]
    lib.gtree_cpu_leaf_bwd_f32.restype = None

    _LIB = lib
    return lib


def last_cpu_counters() -> dict[str, dict]:
    """Returns counters recorded by the most recent CPU traverse / leaf_fwd calls."""
    return {k: dict(v) for k, v in _LAST_COUNTERS.items()}


def _make_meta_desc(
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
) -> tuple[_C_GTreeMetaDesc, tuple]:
    off_t = torch.tensor(meta.level_offsets, dtype=torch.int32)
    sz_t = torch.tensor(meta.level_sizes, dtype=torch.int32)
    bm_t = torch.tensor(beams, dtype=torch.int32)
    desc = _C_GTreeMetaDesc(
        mean_k=meta.mean_k.data_ptr(),
        mean_v=meta.mean_v.data_ptr(),
        count=meta.count.data_ptr(),
        log_cnt=meta.log_cnt.data_ptr(),
        radius=meta.radius.data_ptr() if meta.radius is not None else 0,
        var_k=meta.var_k.data_ptr() if meta.var_k is not None else 0,
        level_offsets=off_t.data_ptr(),
        level_sizes=sz_t.data_ptr(),
        beams=bm_t.data_ptr(),
        H=meta.mean_k.shape[0],
        M_all=meta.mean_k.shape[1],
        D=meta.mean_k.shape[2],
        Dv=meta.mean_v.shape[2],
        depth=meta.depth,
        fanout=meta.fanout,
        leaf_size=meta.leaf_size,
    )
    return desc, (off_t, sz_t, bm_t)


def _ensure_inner_contig_3d(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Returns (tensor, head_stride_elems) without copying when inner (N, D) dims are contiguous."""
    if t.dim() == 3:
        h, n, d = t.shape
        s0, s1, s2 = t.stride()
        if s2 == 1 and (n <= 1 or s1 == d) and (h <= 1 or s0 > 0):
            return t, int(s0)
    tc = t.contiguous()
    return tc, int(tc.stride(0))


def _ensure_inner_contig_4d(t: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    """Returns (tensor, head_stride_elems) without copying when inner (P, leaf, D) dims are contiguous."""
    if t is None:
        return None, 0
    if t.dim() == 4:
        h, p, l, d = t.shape
        s0, s1, s2, s3 = t.stride()
        if s3 == 1 and (l <= 1 or s2 == d) and (p <= 1 or s1 == l * d) and (h <= 1 or s0 > 0):
            return t, int(s0)
    tc = t.contiguous()
    return tc, int(tc.stride(0))


def _make_page_desc(page_view: LeafPageView) -> tuple[_C_GTreeLeafPageDesc, tuple]:
    kf, kf_hs = _ensure_inner_contig_3d(page_view.keys_flat)
    vf, vf_hs = _ensure_inner_contig_3d(page_view.values_flat)
    tok = page_view.tok.contiguous()
    raw_kp = page_view.keys_pages if (page_view.is_contiguous_pages and page_view.keys_pages is not None) else None
    raw_vp = page_view.values_pages if (page_view.is_contiguous_pages and page_view.values_pages is not None) else None
    kp, kp_hs = _ensure_inner_contig_4d(raw_kp)
    vp, vp_hs = _ensure_inner_contig_4d(raw_vp)
    pt = page_view.page_table.contiguous() if page_view.page_table is not None else None
    n_full = int(kp.shape[1]) if (page_view.is_contiguous_pages and kp is not None) else 0
    desc = _C_GTreeLeafPageDesc(
        keys_pages=kp.data_ptr() if kp is not None else 0,
        values_pages=vp.data_ptr() if vp is not None else 0,
        keys_flat=kf.data_ptr(),
        values_flat=vf.data_ptr(),
        tok=tok.data_ptr(),
        page_table=pt.data_ptr() if pt is not None else 0,
        H=kf.shape[0],
        N=page_view.n_tokens,
        L=page_view.n_leaves,
        n_full_pages=n_full,
        leaf_size=page_view.leaf_size,
        D=kf.shape[-1],
        Dv=vf.shape[-1],
        key_dtype=_torch_dtype_code(kf.dtype),
        val_dtype=_torch_dtype_code(vf.dtype),
        has_page_table=1 if pt is not None else 0,
        k_pages_head_stride=kp_hs if (kp is not None and kf.shape[0] > 1) else 0,
        v_pages_head_stride=vp_hs if (vp is not None and kf.shape[0] > 1) else 0,
        k_flat_head_stride=kf_hs if kf.shape[0] > 1 else 0,
        v_flat_head_stride=vf_hs if kf.shape[0] > 1 else 0,
    )
    return desc, (kf, vf, tok, kp, vp, pt)


def cpu_traverse(
    qh: torch.Tensor,
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
    scale: float,
    keep_sets: bool = False,
    budget: RowBudget | None = None,
    qlogit: torch.Tensor | None = None,
    jensen_select: bool = False,
    jensen_logits: bool = False,
    max_threads: int = 0,
) -> TraversalPlan:
    """Runs Block 1 (sublinear tree traversal) on the native C++20 SIMD CPU engine."""
    lib = load_cpu_lib()
    h, c, _ = qh.shape
    dv = meta.mean_v.shape[-1]
    b_leaf = beams[-1]

    qf = qh.detach().float().contiguous()
    ql = None if qlogit is None else qlogit.detach().float().contiguous()

    # Budget configuration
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
            k_hard_t = torch.round(k_soft).to(torch.int32).contiguous()
        if budget.pen_k is not None:
            tokens = clamp_up_ste(budget.pen_k.clamp(min=1.0), float(b_leaf)) * meta.leaf_size

    # Total summary candidate width T_sum
    t_sum = meta.level_sizes[0] + sum(beams[i] * meta.fanout for i in range(meta.depth - 1))
    t_sets = sum(beams)

    out_leaf_ids = torch.empty((h, c, b_leaf), dtype=torch.int32)
    out_leaf_act = torch.empty((h, c, b_leaf), dtype=torch.uint8) if budget_kind != 0 else None
    out_sum_gids = torch.empty((h, c, t_sum), dtype=torch.int32)
    out_sum_logits = torch.empty((h, c, t_sum), dtype=torch.float32)
    out_sum_valid = torch.empty((h, c, t_sum), dtype=torch.uint8)
    out_sum_m = torch.empty((h, c), dtype=torch.float32)
    out_sum_l = torch.empty((h, c), dtype=torch.float32)
    out_sum_o = torch.empty((h, c, dv), dtype=torch.float32)
    out_scored = torch.empty((h, c), dtype=torch.int64)
    out_expected = torch.empty((h, c), dtype=torch.float32) if budget_kind != 0 else None
    out_sets_flat = torch.empty((h, c, t_sets), dtype=torch.int32) if keep_sets else None

    meta_desc, _keep = _make_meta_desc(meta, beams)
    counters = _C_GTreeKernelCounters()

    lib.gtree_cpu_traverse_f32(
        qf.data_ptr(),
        ql.data_ptr() if ql is not None else 0,
        ctypes.byref(meta_desc),
        c,
        float(scale),
        budget_kind,
        mass_p,
        k_hard_t.data_ptr() if k_hard_t is not None else 0,
        1 if jensen_select else 0,
        1 if jensen_logits else 0,
        int(max_threads),
        out_leaf_ids.data_ptr(),
        out_leaf_act.data_ptr() if out_leaf_act is not None else 0,
        out_sum_gids.data_ptr(),
        out_sum_logits.data_ptr(),
        out_sum_valid.data_ptr(),
        out_sum_m.data_ptr(),
        out_sum_l.data_ptr(),
        out_sum_o.data_ptr(),
        out_scored.data_ptr(),
        out_expected.data_ptr() if out_expected is not None else 0,
        out_sets_flat.data_ptr() if out_sets_flat is not None else 0,
        ctypes.byref(counters),
    )

    _LAST_COUNTERS["traverse"] = {
        "queries_processed": counters.queries_processed,
        "candidates_scored": counters.candidates_scored,
        "bytes_meta_read": counters.bytes_meta_read,
        "threads_used": counters.threads_or_warps_used,
        "scratch_bytes_per_thread": counters.smem_bytes_per_block,
    }

    sets = None
    if keep_sets and out_sets_flat is not None:
        sets = []
        off = 0
        for b in beams:
            sets.append(out_sets_flat[..., off : off + b].to(torch.long))
            off += b

    return TraversalPlan(
        leaf_ids=out_leaf_ids,
        leaf_active=out_leaf_act.bool() if out_leaf_act is not None else None,
        leaf_bias=None,
        sum_gids=out_sum_gids,
        sum_logits=out_sum_logits,
        sum_valid=out_sum_valid.bool(),
        summary_state=SummaryState(m=out_sum_m, l=out_sum_l, o=out_sum_o),
        scored=out_scored,
        sets=sets,
        expected=out_expected,
        tokens=tokens,
        sum_needs_autograd=False,
    )


def cpu_leaf_worker_fwd(
    ql: torch.Tensor,
    page_view: LeafPageView,
    leaf_ids: torch.Tensor,
    leaf_active: torch.Tensor | None,
    leaf_bias: torch.Tensor | None,
    summary_state: SummaryState,
    scale: float,
    max_threads: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Runs Block 2 Forward (tiled online softmax over leaves + LSE merge) on the C++20 CPU engine."""
    lib = load_cpu_lib()
    h, c, _ = ql.shape
    b = leaf_ids.shape[-1]
    dv = page_view.values_flat.shape[-1]

    qf = ql.detach().float().contiguous()
    ids_i32 = leaf_ids.to(torch.int32).contiguous()
    act_u8 = leaf_active.to(torch.uint8).contiguous() if leaf_active is not None else None
    lb_f32 = leaf_bias.detach().float().contiguous() if leaf_bias is not None else None
    sm = summary_state.m.detach().float().contiguous()
    sl = summary_state.l.detach().float().contiguous()
    so = summary_state.o.detach().float().contiguous()

    out = torch.empty((h, c, dv), dtype=torch.float32)
    out_lse = torch.empty((h, c), dtype=torch.float32)

    page_desc, _keep = _make_page_desc(page_view)
    counters = _C_GTreeKernelCounters()

    lib.gtree_cpu_leaf_fwd_f32(
        qf.data_ptr(),
        ctypes.byref(page_desc),
        ids_i32.data_ptr(),
        act_u8.data_ptr() if act_u8 is not None else 0,
        lb_f32.data_ptr() if lb_f32 is not None else 0,
        sm.data_ptr(),
        sl.data_ptr(),
        so.data_ptr(),
        c,
        b,
        float(scale),
        int(max_threads),
        out.data_ptr(),
        out_lse.data_ptr(),
        ctypes.byref(counters),
    )

    _LAST_COUNTERS["leaf_fwd"] = {
        "queries_processed": counters.queries_processed,
        "leaves_read": counters.leaves_read,
        "tokens_read": counters.tokens_read,
        "bytes_leaf_read": counters.bytes_leaf_read,
        "threads_used": counters.threads_or_warps_used,
        "scratch_bytes_per_thread": counters.smem_bytes_per_block,
    }
    return out, out_lse


def cpu_leaf_worker_bwd(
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
    max_threads: int = 0,
    jensen_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Runs Block 2 Backward (recomputed online softmax -> dQ, d_leaf_bias, d_sum_logits) on CPU."""
    lib = load_cpu_lib()
    h, c, d_dim = ql.shape
    b = leaf_ids.shape[-1]
    t_sum = sum_gids.shape[-1]

    do_f = torch.zeros_like(out, dtype=torch.float32) if d_out is None else d_out.detach().float().contiguous()
    dlse_f = d_lse.detach().float().contiguous() if d_lse is not None else None
    qf = ql.detach().float().contiguous()
    of = out.detach().float().contiguous()
    lf = lse.detach().float().contiguous()
    ids_i32 = leaf_ids.to(torch.int32).contiguous()
    act_u8 = leaf_active.to(torch.uint8).contiguous() if leaf_active is not None else None
    lb_f32 = leaf_bias.detach().float().contiguous() if leaf_bias is not None else None
    sg_i32 = sum_gids.to(torch.int32).contiguous()
    sl_f32 = sum_logits.detach().float().contiguous()
    sv_u8 = sum_valid.to(torch.uint8).contiguous()

    out_dq = torch.empty((h, c, d_dim), dtype=torch.float32)
    out_dlb = torch.empty((h, c, b), dtype=torch.float32) if need_d_leaf_bias else None
    out_dsl = torch.empty((h, c, t_sum), dtype=torch.float32) if need_d_sum_logits else None

    page_desc, _keep_p = _make_page_desc(page_view)
    meta_desc, _keep_m = _make_meta_desc(meta, tuple([1] * meta.depth))

    lib.gtree_cpu_leaf_bwd_f32(
        do_f.data_ptr(),
        dlse_f.data_ptr() if dlse_f is not None else 0,
        qf.data_ptr(),
        of.data_ptr(),
        lf.data_ptr(),
        ctypes.byref(page_desc),
        ctypes.byref(meta_desc),
        ids_i32.data_ptr(),
        act_u8.data_ptr() if act_u8 is not None else 0,
        lb_f32.data_ptr() if lb_f32 is not None else 0,
        sg_i32.data_ptr(),
        sl_f32.data_ptr(),
        sv_u8.data_ptr(),
        c,
        b,
        t_sum,
        float(scale),
        1 if need_d_leaf_bias else 0,
        1 if need_d_sum_logits else 0,
        1 if jensen_logits else 0,
        int(max_threads),
        out_dq.data_ptr(),
        out_dlb.data_ptr() if out_dlb is not None else 0,
        out_dsl.data_ptr() if out_dsl is not None else 0,
    )
    return out_dq.to(ql.dtype), out_dlb, out_dsl
