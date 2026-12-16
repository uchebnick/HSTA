from __future__ import annotations

import pytest
import torch

from gtree import build_tree, GTree
from gtree.resources import (
    ARCH_PROFILES,
    analyze_resources,
    select_tile_config,
    GTreeResourceReport,
)


def test_analyze_resources_across_architectures():
    # Test analyze_resources across sm_80, sm_89, sm_90, sm_100, cpu_m4, cpu_x86
    H, N, D, Dv, leaf = 2, 256, 128, 128, 32
    keys = torch.randn(H, N, D)
    values = torch.randn(H, N, Dv)
    tree = build_tree(keys, values, leaf=leaf, fanout=4)
    beams = (2, 2)
    c_rows = 16

    arch_names = ["sm_80", "sm_89", "sm_90", "sm_100", "cpu_m4", "cpu_x86"]
    for arch in arch_names:
        report = analyze_resources(tree, beams=beams, c_rows=c_rows, arch=arch)
        assert isinstance(report, GTreeResourceReport)
        assert report.arch == arch

        # Verify warp counts > 0
        assert report.traverse_kernel.warps_per_cta > 0
        assert report.leaf_fwd_kernel.warps_per_cta > 0
        assert report.leaf_bwd_kernel.warps_per_cta > 0

        # Verify SMEM > 0 (or valid L1/SMEM usage)
        assert report.traverse_kernel.smem_bytes_per_cta > 0
        assert report.leaf_fwd_kernel.smem_bytes_per_cta > 0

        # Verify occupancy in (0, 1]
        assert 0.0 < report.traverse_kernel.occupancy <= 1.0
        assert 0.0 < report.leaf_fwd_kernel.occupancy <= 1.0

        # Verify per-level table bytes > 0
        assert len(report.levels) > 0
        for lv in report.levels:
            assert lv.node_table_bytes > 0

        # Verify memory tier breakdown attributes exist and are non-negative
        mt = report.memory_tiers
        assert mt.registers_bytes_per_cta > 0
        assert mt.smem_l1_bytes_per_cta > 0
        assert mt.l2_working_set_bytes > 0
        assert mt.vram_tree_metadata_bytes > 0
        assert mt.vram_leaf_payload_bytes > 0

        # Verify format_table() returns non-empty string with expected sections
        tbl = report.format_table()
        assert isinstance(tbl, str)
        assert len(tbl) > 0
        assert "gtree Resource Report" in tbl
        assert "Kernels" in tbl
        assert "Tree Levels" in tbl
        assert "Memory Hierarchy Footprint" in tbl


def test_select_tile_config_smem_limits():
    # Verify select_tile_config fits SMEM limits for sm_80 and sm_89 at D=128 and D=256
    architectures = ["sm_80", "sm_89"]
    dimensions = [128, 256]

    for arch in architectures:
        prof = ARCH_PROFILES[arch]
        for d in dimensions:
            dv = d
            leaf_size = 64
            max_cands = 256

            cfg = select_tile_config(arch, d, dv, leaf_size, max_cands)
            assert cfg.arch == arch

            # Calculate SMEM usage for Block 2 forward with this tile config
            # SMEM = Q tile + stages * (K_tile + V_tile) + scores scratch
            elem_bytes = 2  # fp16
            leaf_fwd_smem = (
                cfg.leaf_q_per_cta * d * 4  # Q tile fp32
                + cfg.leaf_stages * cfg.leaf_tile_tokens * (d * elem_bytes + dv * elem_bytes)
                + cfg.leaf_q_per_cta * cfg.leaf_tile_tokens * 4
            )

            # Must fit within SM architecture SMEM per CU limit
            assert leaf_fwd_smem <= prof.smem_per_cu_bytes, (
                f"Arch {arch} D={d}: leaf_fwd_smem ({leaf_fwd_smem} bytes) exceeds limit ({prof.smem_per_cu_bytes} bytes)"
            )
