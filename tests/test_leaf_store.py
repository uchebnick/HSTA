from __future__ import annotations

import pytest
import torch

from gtree import build_tree, to_leaf_layout, GTree
from gtree.leaf_store import (
    ResidentLeafStore,
    TieredLeafStore,
    deduplicate_leaves,
    LeafCSR,
    LeafPageView,
    PageIOStats,
)


def test_resident_leaf_store_token_and_leaf_layout():
    # Test token layout and leaf layout, including non-multiple N (partial tail page)
    # H=2, N=10, leaf_size=4, D=16, Dv=16
    H, N, leaf_size, D, Dv = 2, 10, 4, 16, 16
    keys = torch.randn(H, N, D)
    values = torch.randn(H, N, Dv)

    # 1. Token layout tree using build_tree
    tree_token = build_tree(keys, values, leaf=leaf_size, fanout=2)
    store_token = ResidentLeafStore(tree_token)
    assert not store_token.is_leaf_layout
    leaf_ids = torch.randint(0, store_token.n_leaves, (H, 3, 2), dtype=torch.long)
    view_token = store_token.resolve(leaf_ids, collect_stats=True)
    assert not view_token.is_contiguous_pages
    assert view_token.keys_pages is None
    assert view_token.values_pages is None
    assert view_token.tail_keys is None
    assert view_token.tail_values is None
    assert view_token.io_stats.cache_hits == view_token.io_stats.unique_leaves

    # 2. Leaf layout tree (to_leaf_layout) with partial tail page (N=10, leaf=4 -> 2 full pages of 4, tail of 2)
    tree_leaf = to_leaf_layout(build_tree(keys, values, leaf=leaf_size, fanout=2))
    store_leaf = ResidentLeafStore(tree_leaf)
    assert store_leaf.is_leaf_layout
    assert store_leaf._full_pages == 2  # 10 // 4 = 2
    assert store_leaf._tail_keys is not None
    assert store_leaf._tail_keys.shape[-2] == 2  # remainder 2

    view_leaf = store_leaf.resolve(leaf_ids, collect_stats=True)
    assert view_leaf.is_contiguous_pages
    assert view_leaf.keys_pages is not None
    assert view_leaf.values_pages is not None
    assert view_leaf.tail_keys is not None
    assert view_leaf.tail_values is not None


def test_deduplicate_leaves_variants():
    H, C, B = 2, 4, 3
    leaf_ids = torch.tensor([
        [[0, 1, 0],
         [2, 2, 1],
         [0, 1, 2],
         [3, 3, 3]],
        [[1, 1, 1],
         [0, 2, 0],
         [3, 3, 3],
         [1, 2, 3]]
    ], dtype=torch.long)

    # Without active mask, without CSR
    uniq, csr, total_refs = deduplicate_leaves(leaf_ids, active=None, build_csr=False)
    assert len(uniq) == H
    assert csr is None
    assert total_refs == H * C * B

    # With active mask
    active = torch.tensor([
        [[True, True, False],
         [True, False, True],
         [False, True, True],
         [True, True, True]],
        [[True, False, True],
         [True, True, False],
         [False, False, False],
         [True, True, True]]
    ], dtype=torch.bool)

    uniq_act, csr_act, total_refs_act = deduplicate_leaves(leaf_ids, active=active, build_csr=False)
    assert total_refs_act == int(active.sum().item())

    # With build_csr=True and verify CSR indptr, query_rows, beam_slots exact leaf memberships
    uniq_csr, csr_obj, total_refs_csr = deduplicate_leaves(leaf_ids, active=active, build_csr=True)
    assert csr_obj is not None
    assert isinstance(csr_obj, LeafCSR)

    for hi in range(H):
        u_ids = csr_obj.unique_leaves[hi]
        indptr = csr_obj.indptr[hi]
        q_rows = csr_obj.query_rows[hi]
        b_slots = csr_obj.beam_slots[hi]

        assert indptr[0] == 0
        assert indptr[-1] == q_rows.numel()
        assert indptr.numel() == u_ids.numel() + 1

        # Verify reconstruction: for each unique leaf index u_idx, the queried row/slot values match original leaf_ids
        for i, leaf_val in enumerate(u_ids.tolist()):
            start = indptr[i].item()
            end = indptr[i+1].item()
            segment_qr = q_rows[start:end]
            segment_bs = b_slots[start:end]
            for qr, bs in zip(segment_qr.tolist(), segment_bs.tolist()):
                if active is None or active[hi, qr, bs]:
                    assert leaf_ids[hi, qr, bs].item() == leaf_val


def test_tiered_leaf_store_lru_and_stats():
    H, N, leaf_size, D, Dv = 1, 32, 4, 8, 8
    keys = torch.randn(H, N, D)
    values = torch.randn(H, N, Dv)
    tree = build_tree(keys, values, leaf=leaf_size, fanout=2)

    # Cache capacity = 2 pages per head (total leaves = 32 // 4 = 8 leaves)
    tiered = TieredLeafStore.from_tree(tree, cache_pages_per_head=2)
    assert tiered.cap == 2
    assert tiered.page_table.shape == (H, tiered.n_leaves)

    # Request leaf 0 twice -> first miss, second hit
    req1 = torch.tensor([[[0, 0]]], dtype=torch.long)  # [H=1, C=1, B=2] referencing leaf 0
    view1 = tiered.resolve(req1, collect_stats=True)
    stats1 = view1.io_stats
    assert stats1.cache_misses > 0
    assert stats1.cache_hits == 0

    view2 = tiered.resolve(req1, collect_stats=True)
    stats2 = view2.io_stats
    assert stats2.cache_hits > 0
    assert stats2.cache_misses == 0
    assert stats2.reuse_factor > 1.0

    # Eviction: request leaf 1 and leaf 2 when capacity is 2
    req_evict = torch.tensor([[[1, 2]]], dtype=torch.long)
    view3 = tiered.resolve(req_evict, collect_stats=True)
    assert view3.io_stats.cache_misses > 0

    # RuntimeError when a single chunk unique leaves exceed cache capacity (cap=2, request 3 unique leaves: 3, 4, 5)
    req_overflow = torch.tensor([[[3, 4, 5]]], dtype=torch.long)
    with pytest.raises(RuntimeError, match="exceeding cache capacity"):
        tiered.resolve(req_overflow, collect_stats=True)
