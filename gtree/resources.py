"""Warp occupancy, tile planning, and multi-level memory-hierarchy accounting for gtree (gtree.resources).

Computes analytical + observed resource budgets for both kernels (Block 1 Tree Traversal and
Block 2 Leaf/Segment Worker, forward and backward) across GPU architectures (sm_80, sm_89, sm_90,
sm_100) and CPUs (Apple Silicon M4 / x86 AVX2), tracking:
  - GPU compute resources per kernel & tree level:
      warps_per_cta, threads_per_cta, registers_per_thread, smem_bytes_per_cta,
      blocks_per_sm, active_warps_per_sm, theoretical_occupancy, total_warps_launched.
  - Memory footprint and traffic across every hierarchy tier:
      Registers -> SMEM/L1 -> L2 -> VRAM/HBM -> Host RAM -> SSD/NVMe.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .tree import GTree


@dataclass(frozen=True)
class ArchProfile:
    """Hardware specification for GPU SM architectures or CPU targets."""

    name: str
    kind: str  # "cuda" or "cpu"
    compute_units: int  # SMs on GPU, cores on CPU
    warp_size: int  # 32 on CUDA, SIMD float32 lanes on CPU (4 NEON, 8 AVX2, 16 AVX-512)
    max_warps_per_cu: int
    max_blocks_per_cu: int
    regs_per_cu: int  # 32-bit registers per SM (65536 on sm_80/sm_89)
    max_regs_per_thread: int
    smem_per_cu_bytes: int  # max configurable SMEM per SM (L1d per core on CPU)
    l2_bytes: int
    vram_bytes: int  # HBM/GDDR on GPU (unified RAM on Apple Silicon)
    host_ram_bytes: int
    hbm_bw_gbs: float  # VRAM/RAM bandwidth in GB/s
    ssd_bw_gbs: float  # NVMe sequential/random-page bandwidth in GB/s
    has_cp_async: bool = False
    has_tma: bool = False


ARCH_PROFILES: dict[str, ArchProfile] = {
    "sm_80": ArchProfile(
        name="sm_80",
        kind="cuda",
        compute_units=108,  # A100 SXM4
        warp_size=32,
        max_warps_per_cu=64,
        max_blocks_per_cu=32,
        regs_per_cu=65536,
        max_regs_per_thread=255,
        smem_per_cu_bytes=164 * 1024,
        l2_bytes=40 * 1024 * 1024,
        vram_bytes=80 * 1024**3,
        host_ram_bytes=256 * 1024**3,
        hbm_bw_gbs=2039.0,
        ssd_bw_gbs=7.0,
        has_cp_async=True,
        has_tma=False,
    ),
    "sm_89": ArchProfile(
        name="sm_89",
        kind="cuda",
        compute_units=128,  # RTX 4090 (128 SMs; 4090-48GB / L40S 142 SMs)
        warp_size=32,
        max_warps_per_cu=48,
        max_blocks_per_cu=24,
        regs_per_cu=65536,
        max_regs_per_thread=255,
        smem_per_cu_bytes=100 * 1024,
        l2_bytes=72 * 1024 * 1024,
        vram_bytes=48 * 1024**3,
        host_ram_bytes=128 * 1024**3,
        hbm_bw_gbs=1008.0,
        ssd_bw_gbs=7.0,
        has_cp_async=True,
        has_tma=False,
    ),
    "sm_90": ArchProfile(
        name="sm_90",
        kind="cuda",
        compute_units=132,  # H100 SXM
        warp_size=32,
        max_warps_per_cu=64,
        max_blocks_per_cu=32,
        regs_per_cu=65536,
        max_regs_per_thread=255,
        smem_per_cu_bytes=228 * 1024,
        l2_bytes=50 * 1024 * 1024,
        vram_bytes=80 * 1024**3,
        host_ram_bytes=512 * 1024**3,
        hbm_bw_gbs=3350.0,
        ssd_bw_gbs=14.0,
        has_cp_async=True,
        has_tma=True,
    ),
    "sm_100": ArchProfile(
        name="sm_100",
        kind="cuda",
        compute_units=148,  # B200
        warp_size=32,
        max_warps_per_cu=64,
        max_blocks_per_cu=32,
        regs_per_cu=65536,
        max_regs_per_thread=255,
        smem_per_cu_bytes=228 * 1024,
        l2_bytes=126 * 1024 * 1024,
        vram_bytes=192 * 1024**3,
        host_ram_bytes=512 * 1024**3,
        hbm_bw_gbs=8000.0,
        ssd_bw_gbs=14.0,
        has_cp_async=True,
        has_tma=True,
    ),
    "cpu_m4": ArchProfile(
        name="cpu_m4",
        kind="cpu",
        compute_units=10,
        warp_size=4,  # 128-bit NEON = 4 fp32 lanes
        max_warps_per_cu=4,
        max_blocks_per_cu=1,
        regs_per_cu=32 * 4,
        max_regs_per_thread=32,
        smem_per_cu_bytes=128 * 1024,  # L1d per P-core
        l2_bytes=16 * 1024 * 1024,
        vram_bytes=16 * 1024**3,
        host_ram_bytes=16 * 1024**3,
        hbm_bw_gbs=120.0,
        ssd_bw_gbs=3.5,
    ),
    "cpu_x86": ArchProfile(
        name="cpu_x86",
        kind="cpu",
        compute_units=32,
        warp_size=8,  # 256-bit AVX2 = 8 fp32 lanes
        max_warps_per_cu=4,
        max_blocks_per_cu=2,
        regs_per_cu=16 * 8,
        max_regs_per_thread=16,
        smem_per_cu_bytes=48 * 1024,  # L1d
        l2_bytes=64 * 1024 * 1024,
        vram_bytes=128 * 1024**3,
        host_ram_bytes=128 * 1024**3,
        hbm_bw_gbs=180.0,
        ssd_bw_gbs=7.0,
    ),
}


@dataclass(frozen=True)
class KernelTileConfig:
    """Tile & warp launch configuration for Block 1 (traversal) and Block 2 (leaf worker)."""

    arch: str
    # Block 1: Tree Traversal
    trav_q_per_cta: int
    trav_warps_per_cta: int
    trav_regs_per_thread: int
    # Block 2: Leaf Worker Forward
    leaf_q_per_cta: int
    leaf_warps_per_cta: int
    leaf_tile_tokens: int   # tokens per inner SMEM tile (<= leaf_size)
    leaf_stages: int        # double-buffering stages (1 or 2)
    leaf_regs_per_thread: int
    # Block 2: Leaf Worker Backward
    bwd_q_per_cta: int
    bwd_warps_per_cta: int
    bwd_regs_per_thread: int


def select_tile_config(
    arch: str, d: int, dv: int, leaf_size: int, max_cands: int, dtype_bytes: int = 2
) -> KernelTileConfig:
    """Picks an architecture-tuned tile and warp config respecting SMEM and register limits."""
    prof = ARCH_PROFILES.get(arch, ARCH_PROFILES["sm_89"])
    if prof.kind == "cpu":
        # Keep per-thread L1d working set <= half L1d
        tile = min(leaf_size, 64)
        while tile > 8 and (tile * (d + dv) * dtype_bytes + (d + dv) * 4) > prof.smem_per_cu_bytes // 2:
            tile //= 2
        return KernelTileConfig(
            arch=prof.name,
            trav_q_per_cta=1,
            trav_warps_per_cta=1,
            trav_regs_per_thread=16,
            leaf_q_per_cta=1,
            leaf_warps_per_cta=1,
            leaf_tile_tokens=tile,
            leaf_stages=1,
            leaf_regs_per_thread=16,
            bwd_q_per_cta=1,
            bwd_warps_per_cta=1,
            bwd_regs_per_thread=16,
        )

    # CUDA: one warp per query row in Block 1 (each warp cooperates across D via shuffles)
    trav_warps = 4 if (prof.name == "sm_89" or max_cands <= 256) else 8
    trav_q = trav_warps  # 1 warp = 1 query row for zero cross-warp sync in traversal

    # Block 2 Forward/Backward: keep SMEM <= half SM capacity so >=2 CTAs/SM run concurrently
    smem_target = (prof.smem_per_cu_bytes // 2) if prof.name == "sm_89" else int(prof.smem_per_cu_bytes * 0.45)
    leaf_warps = 4 if prof.name == "sm_89" else 8
    leaf_q = leaf_warps
    bwd_warps = leaf_warps
    bwd_q = leaf_warps

    leaf_tile = min(leaf_size, 64)
    q_bytes = leaf_q * (d + dv) * 4
    while leaf_tile > 8 and (q_bytes + leaf_tile * (d + dv) * dtype_bytes + leaf_q * leaf_tile * 4) > smem_target:
        leaf_tile //= 2
    stages = 2 if (q_bytes + 2 * leaf_tile * (d + dv) * dtype_bytes + leaf_q * leaf_tile * 4) <= smem_target else 1

    return KernelTileConfig(
        arch=prof.name,
        trav_q_per_cta=trav_q,
        trav_warps_per_cta=trav_warps,
        trav_regs_per_thread=64 if d <= 128 else 96,
        leaf_q_per_cta=leaf_q,
        leaf_warps_per_cta=leaf_warps,
        leaf_tile_tokens=leaf_tile,
        leaf_stages=stages,
        leaf_regs_per_thread=80 if d <= 128 else 112,
        bwd_q_per_cta=bwd_q,
        bwd_warps_per_cta=bwd_warps,
        bwd_regs_per_thread=96 if d <= 128 else 128,
    )


@dataclass(frozen=True)
class KernelWarpReport:
    """Warp, SMEM, register, and occupancy accounting for one kernel launch."""

    kernel_name: str
    ctas_launched: int
    warps_per_cta: int
    threads_per_cta: int
    total_warps_launched: int
    regs_per_thread: int
    smem_bytes_per_cta: int
    blocks_per_cu_by_warps: int
    blocks_per_cu_by_regs: int
    blocks_per_cu_by_smem: int
    blocks_per_cu: int
    active_warps_per_cu: int
    occupancy: float
    limiter: str  # "warps", "registers", "smem", or "max_blocks"


@dataclass(frozen=True)
class LevelResourceReport:
    """Memory footprint, read traffic, and warp work for a single tree level (top-down index)."""

    level_top_down: int
    level_bottom_up: int
    total_nodes: int
    candidates_per_query: int
    beam_kept: int
    node_table_bytes: int         # bytes of all nodes at this level (mean_k + mean_v + count + optional stats)
    working_set_bytes: int        # unique bytes touched by the chunk at this level
    traffic_per_query_bytes: int  # bytes read from mean_k/mean_v per query row
    fits_in_smem: bool
    fits_in_l2: bool
    recommended_tier: str         # "SMEM/L1", "L2", "VRAM/RAM", or "SSD_PAGED"


@dataclass(frozen=True)
class MemoryTierBreakdown:
    """Byte footprint and per-chunk traffic across the full memory hierarchy."""

    registers_bytes_per_cta: int
    smem_l1_bytes_per_cta: int
    l2_working_set_bytes: int
    vram_tree_metadata_bytes: int
    vram_leaf_payload_bytes: int
    vram_activations_bytes: int
    host_ram_staging_bytes: int
    ssd_resident_payload_bytes: int
    ssd_chunk_read_bytes: int     # estimated bytes if leaves were cold on SSD (unique leaves * page_bytes)
    ssd_est_io_ms: float
    hbm_est_io_ms: float


@dataclass
class GTreeResourceReport:
    """Complete warp + memory-hierarchy report for one gtree layer configuration."""

    arch: str
    h: int
    c: int
    n: int
    d: int
    dv: int
    leaf_size: int
    fanout: int
    beams: tuple[int, ...]
    dtype_bytes: int
    tile_config: KernelTileConfig
    levels: list[LevelResourceReport]
    traverse_kernel: KernelWarpReport
    leaf_fwd_kernel: KernelWarpReport
    leaf_bwd_kernel: KernelWarpReport
    memory_tiers: MemoryTierBreakdown
    speedup_factor_ops_vs_exact: float
    notes: list[str] = field(default_factory=list)

    def format_table(self) -> str:
        """Returns a compact human-readable summary of warps, occupancy, levels, and memory tiers."""
        lines = [
            f"=== gtree Resource Report [{self.arch}] H={self.h} C={self.c} N={self.n} D={self.d} Dv={self.dv} "
            f"leaf={self.leaf_size} fanout={self.fanout} beams={self.beams} ===",
            f"Compute reduction vs exact attention: {self.speedup_factor_ops_vs_exact:.1f}x fewer token-dots",
            "",
            "Kernels (Warps / SMEM / Registers / Occupancy):",
            f"  {'kernel':18s} {'CTAs':>7s} {'warps/CTA':>9s} {'totWarps':>9s} {'regs/T':>6s} "
            f"{'SMEM KB':>8s} {'blk/SM':>6s} {'actW/SM':>7s} {'occ':>6s} {'limiter':>10s}",
        ]
        for kr in (self.traverse_kernel, self.leaf_fwd_kernel, self.leaf_bwd_kernel):
            lines.append(
                f"  {kr.kernel_name:18s} {kr.ctas_launched:7d} {kr.warps_per_cta:9d} {kr.total_warps_launched:9d} "
                f"{kr.regs_per_thread:6d} {kr.smem_bytes_per_cta / 1024:8.1f} {kr.blocks_per_cu:6d} "
                f"{kr.active_warps_per_cu:7d} {kr.occupancy * 100:5.1f}% {kr.limiter:>10s}"
            )
        lines += [
            "",
            "Tree Levels (top-down -> leaves):",
            f"  {'lvl':>3s} {'nodes':>8s} {'cand/q':>7s} {'beam':>6s} {'table KB':>10s} "
            f"{'read/q KB':>10s} {'SMEM':>5s} {'L2':>5s} {'tier':>10s}",
        ]
        for lv in self.levels:
            lines.append(
                f"  {lv.level_top_down:3d} {lv.total_nodes:8d} {lv.candidates_per_query:7d} {lv.beam_kept:6d} "
                f"{lv.node_table_bytes / 1024:10.1f} {lv.traffic_per_query_bytes / 1024:10.1f} "
                f"{'yes' if lv.fits_in_smem else 'no':>5s} {'yes' if lv.fits_in_l2 else 'no':>5s} {lv.recommended_tier:>10s}"
            )
        mt = self.memory_tiers
        lines += [
            "",
            "Memory Hierarchy Footprint & Traffic (per chunk):",
            f"  Registers / CTA     : {mt.registers_bytes_per_cta / 1024:8.1f} KB",
            f"  SMEM / L1 / CTA     : {mt.smem_l1_bytes_per_cta / 1024:8.1f} KB",
            f"  L2 working set      : {mt.l2_working_set_bytes / (1024**2):8.2f} MB",
            f"  VRAM tree metadata  : {mt.vram_tree_metadata_bytes / (1024**2):8.2f} MB  (always resident)",
            f"  VRAM leaf payload   : {mt.vram_leaf_payload_bytes / (1024**2):8.2f} MB  (VRAM today / SSD-paged later)",
            f"  VRAM activations    : {mt.vram_activations_bytes / (1024**2):8.2f} MB",
            f"  Host RAM staging    : {mt.host_ram_staging_bytes / (1024**2):8.2f} MB",
            f"  SSD cold chunk read : {mt.ssd_chunk_read_bytes / (1024**2):8.2f} MB  "
            f"(est SSD {mt.ssd_est_io_ms:.2f} ms vs HBM {mt.hbm_est_io_ms:.3f} ms)",
        ]
        if self.notes:
            lines.append("")
            for n in self.notes:
                lines.append(f"  Note: {n}")
        return "\n".join(lines)


def _compute_occupancy(
    prof: ArchProfile,
    kernel_name: str,
    ctas: int,
    warps_per_cta: int,
    regs_per_thread: int,
    smem_bytes_per_cta: int,
) -> KernelWarpReport:
    threads_per_cta = warps_per_cta * prof.warp_size
    by_warps = max(1, prof.max_warps_per_cu // max(1, warps_per_cta))
    # CUDA allocates registers in warp granularity (aligned up to 256 regs per warp on sm_80/sm_89)
    if prof.kind == "cuda":
        regs_per_warp = ((regs_per_thread * prof.warp_size + 255) // 256) * 256
        regs_per_cta = regs_per_warp * warps_per_cta
    else:
        regs_per_cta = regs_per_thread * threads_per_cta
    by_regs = max(1, prof.regs_per_cu // max(1, regs_per_cta))
    if smem_bytes_per_cta <= 0:
        by_smem = prof.max_blocks_per_cu
    else:
        by_smem = prof.smem_per_cu_bytes // smem_bytes_per_cta
    by_smem = max(0, by_smem)

    candidates = [
        (by_warps, "warps"),
        (by_regs, "registers"),
        (by_smem, "smem"),
        (prof.max_blocks_per_cu, "max_blocks"),
    ]
    blocks_per_cu, limiter = min(candidates, key=lambda pair: pair[0])
    active_warps = blocks_per_cu * warps_per_cta
    occ = active_warps / max(1, prof.max_warps_per_cu)

    return KernelWarpReport(
        kernel_name=kernel_name,
        ctas_launched=ctas,
        warps_per_cta=warps_per_cta,
        threads_per_cta=threads_per_cta,
        total_warps_launched=ctas * warps_per_cta,
        regs_per_thread=regs_per_thread,
        smem_bytes_per_cta=smem_bytes_per_cta,
        blocks_per_cu_by_warps=by_warps,
        blocks_per_cu_by_regs=by_regs,
        blocks_per_cu_by_smem=by_smem,
        blocks_per_cu=blocks_per_cu,
        active_warps_per_cu=active_warps,
        occupancy=occ,
        limiter=limiter,
    )


def analyze_resources(
    tree: GTree,
    beams: tuple[int, ...],
    c_rows: int,
    arch: str = "sm_89",
    unique_leaves_per_head: int | None = None,
    with_jensen: bool = False,
) -> GTreeResourceReport:
    """Computes full per-level warp, SMEM, register, and memory-tier report for a GTree."""
    prof = ARCH_PROFILES.get(arch, ARCH_PROFILES["sm_89"])
    h = int(tree.n_kv)
    n = int(tree.n_tokens)
    d = int(tree.keys.shape[-1])
    dv = int(tree.values.shape[-1])
    leaf = int(tree.leaf)
    fanout = int(tree.fanout)
    depth = int(tree.depth)
    eb = int(tree.keys.element_size())
    veb = int(tree.values.element_size())

    cands_per_level = tree.candidates(beams)
    max_cands = max(cands_per_level)
    cfg = select_tile_config(arch, d, dv, leaf, max_cands, dtype_bytes=eb)

    # Per-level node table & traffic accounting
    level_reports: list[LevelResourceReport] = []
    tree_meta_bytes = 0
    total_trav_read_per_q = 0
    total_summary_terms = sum(cands_per_level)

    for i in range(depth):
        j = depth - 1 - i  # bottom-up index
        lv = tree.levels[j]
        m = int(lv.count.shape[1])
        # mean_k (fp32), mean_v (fp32), count (int64), radius (fp32) + optional var_k (fp32)
        bytes_per_node = d * 4 + dv * 4 + 8 + 4 + (d * 4 if (with_jensen or lv.var_k is not None) else 0)
        table_bytes = h * m * bytes_per_node
        tree_meta_bytes += table_bytes
        kc = cands_per_level[i]
        read_per_q = kc * (d * 4 + dv * 4 + 4 + (d * 4 if with_jensen else 0))
        total_trav_read_per_q += read_per_q
        # Working set across the chunk (bounded by table size)
        ws_bytes = min(table_bytes, h * c_rows * read_per_q)
        fits_smem = (m * (d * 4 + 4)) <= prof.smem_per_cu_bytes
        fits_l2 = ws_bytes <= prof.l2_bytes
        tier = "SMEM/L1" if fits_smem else ("L2" if fits_l2 else "VRAM/RAM")
        level_reports.append(
            LevelResourceReport(
                level_top_down=i,
                level_bottom_up=j,
                total_nodes=m,
                candidates_per_query=kc,
                beam_kept=beams[i],
                node_table_bytes=table_bytes,
                working_set_bytes=ws_bytes,
                traffic_per_query_bytes=read_per_q,
                fits_in_smem=fits_smem,
                fits_in_l2=fits_l2,
                recommended_tier=tier,
            )
        )

    # Leaf payload (tok + keys + values)
    n_leaves = int(tree.levels[0].count.shape[1])
    tok_bytes = h * n_leaves * leaf * 8
    tree_meta_bytes += tok_bytes
    leaf_payload_bytes = h * n * (d * eb + dv * veb)

    # Estimate unique leaves per head when not measured
    if unique_leaves_per_head is None:
        # Conservative birthday/coupon-collector upper estimate: min(n_leaves, c_rows * beams[-1] * 0.65)
        est_uniq = min(n_leaves, max(beams[-1], int(math.ceil(c_rows * beams[-1] * 0.65))))
    else:
        est_uniq = min(n_leaves, int(unique_leaves_per_head))
    page_bytes = leaf * (d * eb + dv * veb)

    # Kernel 1: Tree Traversal SMEM = Q rows + candidate scores/indices + per-warp scratch
    trav_smem = (
        cfg.trav_q_per_cta * d * 4  # Q tile in fp32
        + cfg.trav_q_per_cta * max_cands * (4 + 4)  # candidate logits (f32) + ids (i32)
        + cfg.trav_q_per_cta * dv * 4  # summary accumulator o_s
    )
    trav_ctas = h * math.ceil(max(1, c_rows) / cfg.trav_q_per_cta)
    trav_report = _compute_occupancy(
        prof, "block1_traverse", trav_ctas, cfg.trav_warps_per_cta, cfg.trav_regs_per_thread, trav_smem
    )

    # Kernel 2 Forward: Leaf Worker SMEM = Q tile + stages * (K_tile + V_tile) + per-warp reduction scratch
    leaf_fwd_smem = (
        cfg.leaf_q_per_cta * d * 4  # Q tile (fp32)
        + cfg.leaf_stages * cfg.leaf_tile_tokens * (d * eb + dv * veb)  # K & V leaf tile buffer
        + cfg.leaf_q_per_cta * cfg.leaf_tile_tokens * 4  # scores scratch S_tile
    )
    leaf_fwd_ctas = h * math.ceil(max(1, c_rows) / cfg.leaf_q_per_cta)
    leaf_fwd_report = _compute_occupancy(
        prof, "block2_leaf_fwd", leaf_fwd_ctas, cfg.leaf_warps_per_cta, cfg.leaf_regs_per_thread, leaf_fwd_smem
    )

    # Kernel 2 Backward: Leaf Worker SMEM = Q + dO + K_tile + V_tile + S/P tile
    leaf_bwd_smem = (
        cfg.bwd_q_per_cta * (d + dv) * 4  # Q + dO
        + cfg.leaf_tile_tokens * (d * eb + dv * veb)  # K + V leaf tile
        + cfg.bwd_q_per_cta * cfg.leaf_tile_tokens * 4  # P / dS tile
    )
    leaf_bwd_ctas = h * math.ceil(max(1, c_rows) / cfg.bwd_q_per_cta)
    leaf_bwd_report = _compute_occupancy(
        prof, "block2_leaf_bwd", leaf_bwd_ctas, cfg.bwd_warps_per_cta, cfg.bwd_regs_per_thread, leaf_bwd_smem
    )

    # Memory hierarchy totals
    l2_ws = sum(lv.working_set_bytes for lv in level_reports) + h * est_uniq * page_bytes
    # Activations saved for backward: out [H,C,Dv], lse [H,C], leaf_ids [H,C,B], sum_ids/logits [H,C,T_sum]
    act_bytes = h * c_rows * (dv * 4 + 4 + beams[-1] * 8 + total_summary_terms * 8)
    ssd_chunk_bytes = h * est_uniq * page_bytes
    host_staging = ssd_chunk_bytes  # pinned host staging buffer for future async SSD->VRAM DMA
    hbm_chunk_bytes = h * c_rows * total_trav_read_per_q + ssd_chunk_bytes
    ssd_io_ms = (ssd_chunk_bytes / (prof.ssd_bw_gbs * 1e9)) * 1e3
    hbm_io_ms = (hbm_chunk_bytes / (prof.hbm_bw_gbs * 1e9)) * 1e3

    mem_tiers = MemoryTierBreakdown(
        registers_bytes_per_cta=leaf_fwd_report.regs_per_thread * leaf_fwd_report.threads_per_cta * 4,
        smem_l1_bytes_per_cta=max(trav_smem, leaf_fwd_smem, leaf_bwd_smem),
        l2_working_set_bytes=l2_ws,
        vram_tree_metadata_bytes=tree_meta_bytes,
        vram_leaf_payload_bytes=leaf_payload_bytes,
        vram_activations_bytes=act_bytes,
        host_ram_staging_bytes=host_staging,
        ssd_resident_payload_bytes=leaf_payload_bytes,
        ssd_chunk_read_bytes=ssd_chunk_bytes,
        ssd_est_io_ms=ssd_io_ms,
        hbm_est_io_ms=hbm_io_ms,
    )

    exact_dots = beams[-1] * leaf + total_summary_terms
    speedup_ops = n / max(1, exact_dots)

    notes: list[str] = []
    if trav_report.blocks_per_cu == 0:
        notes.append("WARNING: Block 1 SMEM exceeds hardware limit; reduce trav_q_per_cta or split candidate loop.")
    if leaf_fwd_report.blocks_per_cu == 0:
        notes.append("WARNING: Block 2 Fwd SMEM exceeds hardware limit; reduce leaf_tile_tokens or leaf_stages.")
    if leaf_payload_bytes > prof.vram_bytes * 0.5:
        notes.append("Leaf payload exceeds 50% of VRAM -> enable TieredLeafStore (SSD-paged mode).")

    return GTreeResourceReport(
        arch=prof.name,
        h=h,
        c=c_rows,
        n=n,
        d=d,
        dv=dv,
        leaf_size=leaf,
        fanout=fanout,
        beams=beams,
        dtype_bytes=eb,
        tile_config=cfg,
        levels=level_reports,
        traverse_kernel=trav_report,
        leaf_fwd_kernel=leaf_fwd_report,
        leaf_bwd_kernel=leaf_bwd_report,
        memory_tiers=mem_tiers,
        speedup_factor_ops_vs_exact=speedup_ops,
        notes=notes,
    )
