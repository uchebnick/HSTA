"""Exhaustive parity & integration tests for the two-block split engine (split_ref, split_cpu)."""

from __future__ import annotations

import pytest
import torch

from gtree import (
    GTreeOpts,
    ResidentLeafStore,
    RowBudget,
    TieredLeafStore,
    build_tree,
    head_penalty_leaves,
    head_rows,
    mix_summaries,
    parse_gtree,
    split_tree_attend,
    to_leaf_layout,
    tree_attend,
    tree_attend_lse,
)
from gtree.backends.cpu_backend import last_cpu_counters


def _dtype_tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-5, 2e-5
    if dtype == torch.float16:
        return 1e-3, 2e-3
    return 1e-2, 2e-2


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
@pytest.mark.parametrize("layout", ["token", "leaf"])
@pytest.mark.parametrize("n_tokens", [26, 64])  # 26: partial tail page; 64: exact multiple
@pytest.mark.parametrize("d_config", [(64, 48), (128, 128)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_split_engine_fwd_bwd_parity(impl, layout, n_tokens, d_config, dtype):
    H, N, leaf_size, D, Dv = 2, n_tokens, 8, d_config[0], d_config[1]
    torch.manual_seed(42)
    keys = torch.randn(H, N, D, dtype=dtype)
    values = torch.randn(H, N, Dv, dtype=dtype)
    qh = torch.randn(H, 6, D, dtype=torch.float32)

    tree = build_tree(keys, values, leaf=leaf_size, fanout=2)
    if layout == "leaf":
        tree = to_leaf_layout(tree)
    beams = parse_gtree("gtree:tok:16").resolve(tree)
    cot = torch.randn(H, 6, Dv)

    q_ref = qh.clone().requires_grad_(True)
    o_ref, sc_ref, ex_ref, _ = tree_attend(q_ref, tree, beams, impl="pages")
    (o_ref * cot).sum().backward()

    q_t = qh.clone().requires_grad_(True)
    o_t, sc_t, ex_t, _ = tree_attend(q_t, tree, beams, impl=impl)
    (o_t * cot).sum().backward()

    atol_o, atol_g = _dtype_tol(dtype)
    assert torch.equal(sc_t, sc_ref)
    assert torch.equal(ex_t, ex_ref)
    assert torch.allclose(o_t, o_ref, atol=atol_o, rtol=atol_o)
    assert torch.allclose(q_t.grad, q_ref.grad, atol=atol_g, rtol=atol_g)


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
def test_keep_sets_and_separate_qlogit(impl):
    torch.manual_seed(7)
    H, N, C, D, Dv = 2, 128, 8, 64, 64
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, Dv), leaf=8, fanout=2))
    beams = parse_gtree("gtree:tok:32").resolve(tree)
    q0 = torch.randn(H, C, D)
    ql0 = torch.randn(H, C, D)
    cot = torch.randn(H, C, Dv)

    q_r, ql_r = q0.clone().requires_grad_(True), ql0.clone().requires_grad_(True)
    o_r, sc_r, ex_r, sets_r = tree_attend(q_r, tree, beams, impl="pages", keep_sets=True, qlogit=ql_r)
    (o_r * cot).sum().backward()

    q_t, ql_t = q0.clone().requires_grad_(True), ql0.clone().requires_grad_(True)
    o_t, sc_t, ex_t, sets_t = tree_attend(q_t, tree, beams, impl=impl, keep_sets=True, qlogit=ql_t)
    (o_t * cot).sum().backward()

    assert len(sets_t) == len(sets_r) == tree.depth
    for st, sr in zip(sets_t, sets_r):
        assert torch.equal(st, sr)
    assert torch.allclose(o_t, o_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(ql_t.grad, ql_r.grad, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
@pytest.mark.parametrize("mode", ["mass", "log", "head_hard", "head_soft"])
def test_dynamic_budgets_parity(impl, mode):
    torch.manual_seed(11)
    H, N, C, D, Dv = 2, 256, 8, 64, 48
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, Dv), leaf=8, fanout=4))
    q0 = torch.randn(H, C, D)
    w0 = torch.randn(H, D) * 0.05
    b0 = torch.zeros(H)
    cot = torch.randn(H, C, Dv)

    def _run(target_impl):
        q = q0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        info = {}
        if mode == "mass":
            spec = parse_gtree("gtree:mass:0.85:64")
            beams = spec.resolve(tree)
            budget = RowBudget(mass=0.85)
        elif mode == "log":
            spec = parse_gtree("gtree:log:32:128")
            beams = spec.resolve(tree)
            budget = None
        else:
            spec = parse_gtree("gtree:head:32:128:96")
            beams = spec.resolve(tree)
            kr, bg = head_rows(q, w, b, 32.0, 8)
            pk = head_penalty_leaves(q, w, b, 32.0, 8)
            budget = RowBudget(k_real=kr, budget=bg, pen_k=pk, temp=0.5 if mode == "head_soft" else None)

        o, sc, ex, _ = tree_attend(q, tree, beams, impl=target_impl, budget=budget, info=info)
        loss = (o * cot).sum()
        if "tokens" in info:
            loss = loss + 0.01 * info["tokens"].sum()
        loss.backward()
        return o, sc, ex, info, q.grad, w.grad, b.grad

    o_r, sc_r, ex_r, info_r, gq_r, gw_r, gb_r = _run("pages")
    o_t, sc_t, ex_t, info_t, gq_t, gw_t, gb_t = _run(impl)

    assert torch.equal(sc_t, sc_r)
    assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gq_t, gq_r, atol=5e-5, rtol=5e-5)
    if mode in ("head_hard", "head_soft"):
        assert torch.equal(info_t["k"], info_r["k"])
        assert torch.allclose(info_t["expected"], info_r["expected"], atol=1e-5)
        assert torch.allclose(info_t["tokens"], info_r["tokens"], atol=1e-5)
        assert gw_t is not None and gb_t is not None
        assert torch.allclose(gw_t, gw_r, atol=5e-5, rtol=5e-5)
        assert torch.allclose(gb_t, gb_r, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
@pytest.mark.parametrize("kind", ["jensen_logits", "jensen_both", "vcorr_fallback", "summary_mix_fallback"])
def test_summary_opts_and_fallbacks(impl, kind):
    torch.manual_seed(19)
    H, N, C, D, Dv = 2, 128, 6, 32, 32
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, Dv), leaf=8, fanout=4, var=True, vcorr_rank=4))
    beams = parse_gtree("gtree:tok:32").resolve(tree)
    q0 = torch.randn(H, C, D)
    cot = torch.randn(H, C, Dv)

    mix = None
    if kind == "jensen_logits":
        opts = GTreeOpts(jensen_logits=True)
    elif kind == "jensen_both":
        opts = GTreeOpts(jensen_logits=True, jensen_select=True)
    elif kind == "vcorr_fallback":
        opts = GTreeOpts(vcorr_rank=4, vcorr_min_level=1)
    else:
        opts = GTreeOpts(summary_mix=2, summary_mix_min_level=0)
        probes = torch.randn(H, 2, D) * 0.1
        bias = torch.zeros(H, 2)
        mix = mix_summaries(tree, probes, bias, min_level=0)

    q_r = q0.clone().requires_grad_(True)
    o_r, sc_r, ex_r, _ = tree_attend(q_r, tree, beams, impl="pages", opts=opts, mix=mix)
    (o_r * cot).sum().backward()

    q_t = q0.clone().requires_grad_(True)
    o_t, sc_t, ex_t, _ = tree_attend(q_t, tree, beams, impl=impl, opts=opts, mix=mix)
    (o_t * cot).sum().backward()

    assert torch.equal(sc_t, sc_r)
    assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_t.grad, q_r.grad, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
def test_tree_attend_lse_parity_with_lse_grad(impl):
    torch.manual_seed(23)
    H, N, C, D, Dv = 2, 192, 8, 64, 64
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, Dv), leaf=8, fanout=4))
    beams = parse_gtree("gtree:tok:32").resolve(tree)
    q0 = torch.randn(H, C, D)
    cot_o = torch.randn(H, C, Dv)
    cot_l = torch.randn(H, C)

    q_r = q0.clone().requires_grad_(True)
    o_r, lse_r, sc_r, ex_r = tree_attend_lse(q_r, tree, beams, impl="gather")
    ((o_r * cot_o).sum() + (lse_r * cot_l).sum()).backward()

    q_t = q0.clone().requires_grad_(True)
    o_t, lse_t, sc_t, ex_t = tree_attend_lse(q_t, tree, beams, impl=impl)
    ((o_t * cot_o).sum() + (lse_t * cot_l).sum()).backward()

    assert torch.equal(sc_t, sc_r)
    assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_t, lse_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_t.grad, q_r.grad, atol=5e-5, rtol=5e-5)


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
def test_tiered_leaf_store_ssd_simulation(impl):
    torch.manual_seed(31)
    H, N, C, D, Dv = 2, 160, 6, 32, 32
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, Dv), leaf=8, fanout=4))
    beams = parse_gtree("gtree:tok:24").resolve(tree)
    q0 = torch.randn(H, C, D)
    cot = torch.randn(H, C, Dv)

    q_res = q0.clone().requires_grad_(True)
    o_res, _, _, _ = split_tree_attend(q_res, tree, beams, impl=impl, leaf_store=ResidentLeafStore(tree))
    (o_res * cot).sum().backward()

    tiered = TieredLeafStore.from_tree(tree, cache_pages_per_head=12)
    info = {}
    q_ssd = q0.clone().requires_grad_(True)
    o_ssd, _, _, _ = split_tree_attend(
        q_ssd, tree, beams, impl=impl, chunk=2, leaf_store=tiered, collect_io_stats=True, info=info
    )
    (o_ssd * cot).sum().backward()

    assert torch.allclose(o_ssd, o_res, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_ssd.grad, q_res.grad, atol=5e-5, rtol=5e-5)
    st = info["io_stats"]
    assert st.total_leaf_refs > 0
    assert st.unique_leaves > 0
    assert st.cache_hits + st.cache_misses == st.unique_leaves
    assert st.bytes_ssd_read > 0


@pytest.mark.parametrize("impl", ["split_ref", "split_cpu"])
def test_edge_cases_empty_and_full_beams(impl):
    torch.manual_seed(37)
    H, N, D, Dv = 2, 48, 32, 32
    k = torch.randn(H, N, D)
    v = torch.randn(H, N, Dv)
    tree = to_leaf_layout(build_tree(k, v, leaf=8, fanout=2))
    beams = tree.full_beams()

    q_empty = torch.randn(H, 0, D)
    o0, sc0, ex0, sets0 = split_tree_attend(q_empty, tree, beams, impl=impl, keep_sets=True)
    assert o0.shape == (H, 0, Dv)
    assert sc0.shape == (H, 0) and ex0.shape == (H, 0)
    assert sets0 == []

    # full_beams => 0 summary terms, must equal exact attention!
    q = torch.randn(H, 4, D, requires_grad=True)
    o_full, _, ex_full, _ = split_tree_attend(q, tree, beams, impl=impl)
    o_exact = torch.nn.functional.scaled_dot_product_attention(q[None], k[None], v[None])[0]
    assert torch.allclose(o_full, o_exact, atol=1e-5, rtol=1e-5)
    assert bool((ex_full == N).all())


def test_last_cpu_counters():
    torch.manual_seed(41)
    H, N, D = 2, 128, 64
    tree = to_leaf_layout(build_tree(torch.randn(H, N, D), torch.randn(H, N, D), leaf=8, fanout=4))
    beams = parse_gtree("gtree:tok:32").resolve(tree)
    with torch.no_grad():
        split_tree_attend(torch.randn(H, 8, D), tree, beams, impl="split_cpu")
    c = last_cpu_counters()
    assert c["traverse"]["queries_processed"] == H * 8
    assert c["traverse"]["candidates_scored"] > 0
    assert c["leaf_fwd"]["leaves_read"] > 0
    assert c["leaf_fwd"]["tokens_read"] > 0
