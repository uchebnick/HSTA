"""Comprehensive beam-search kernel parity, gradient, page-table & stress suite for gtree.

Covers `split_ref` and `split_cpu` locally on CPU today, and automatically runs all `split_cuda`
forward/backward/LSE/page-table/stress parity tests when `torch.cuda.is_available()` is True.
"""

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
    pack_tree_meta,
    parse_gtree,
    split_tree_attend,
    to_leaf_layout,
    tree_attend,
    tree_attend_lse,
)
from gtree.backends.cpu_backend import cpu_leaf_worker_bwd, cpu_leaf_worker_fwd
from gtree.split_engine import (
    SummaryState,
    _SplitLeafWorkerFn,
    _block2_leaf_worker_bwd_ref,
    _block2_leaf_worker_fwd_ref,
    block1_traverse_ref,
)


def _active_targets() -> list[tuple[str, str]]:
    targets = [("cpu", "split_ref"), ("cpu", "split_cpu")]
    if torch.cuda.is_available():
        targets.extend([("cuda", "split_ref"), ("cuda", "split_cuda")])
    return targets


def _dtype_tol(dtype: torch.dtype) -> tuple[float, float]:
    if dtype == torch.float32:
        return 1e-4, 1e-4
    if dtype == torch.float16:
        return 5e-3, 5e-3
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    raise ValueError(f"Unsupported dtype: {dtype}")


def _make_tree_and_beams(
    n_tokens: int,
    leaf_size: int,
    fanout: int,
    head_dim: int,
    *,
    h: int = 2,
    dv: int | None = None,
    layout: str = "leaf",
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
    var: bool = False,
    tok_budget: int | None = None,
    seed: int = 123,
):
    dv = head_dim if dv is None else dv
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keys = torch.randn(h, n_tokens, head_dim, generator=gen, dtype=dtype).to(device)
    values = torch.randn(h, n_tokens, dv, generator=gen, dtype=dtype).to(device)
    tree = build_tree(keys, values, leaf=leaf_size, fanout=fanout, var=var, seed=seed)
    if layout == "leaf":
        tree = to_leaf_layout(tree)
    budget_tok = tok_budget if tok_budget is not None else max(leaf_size, min(256, n_tokens // 2))
    beams = parse_gtree(f"gtree:tok:{budget_tok}").resolve(tree)
    return tree, beams, keys, values


# Covering matrix ensuring every value of N in {64, 255, 513, 2048}, leaf_size in {16, 32, 64},
# fanout in {2, 4, 16}, head_dim in {64, 128, 256}, C in {1, 7, 16, 33}, and layout in {token, leaf}
# is exercised without redundant full-Cartesian blowup.
_SHAPE_CASES = [
    # (n_tokens, leaf_size, fanout, head_dim, c_rows, layout, chunk)
    (64, 16, 2, 64, 1, "leaf", None),       # C=1 single query, N=64, leaf=16, fanout=2
    (64, 64, 16, 128, 7, "leaf", None),     # depth=1 single-leaf tree, C=7 non-multiple of BLOCK_Q
    (255, 16, 2, 64, 7, "token", None),     # non-multiple N=255 tail page, token layout
    (255, 32, 4, 128, 16, "leaf", 5),       # non-multiple N=255, leaf=32, fanout=4, chunked
    (255, 64, 16, 256, 33, "leaf", None),   # non-multiple N=255, head_dim=256, C=33
    (513, 16, 16, 128, 16, "leaf", 7),      # non-multiple N=513 (33 leaves -> 64 p2), fanout=16
    (513, 32, 2, 64, 33, "token", None),    # non-multiple N=513, leaf=32, fanout=2, C=33
    (513, 64, 4, 256, 1, "leaf", None),     # non-multiple N=513, leaf=64, head_dim=256, C=1
    (2048, 16, 4, 64, 7, "leaf", 3),        # N=2048, leaf=16, fanout=4, C=7, chunk=3
    (2048, 32, 16, 128, 33, "leaf", 11),    # N=2048, leaf=32, fanout=16, C=33, chunk=11
    (2048, 64, 2, 256, 16, "leaf", None),   # N=2048, leaf=64, fanout=2, head_dim=256
]


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("n_tokens,leaf_size,fanout,head_dim,c_rows,layout,chunk", _SHAPE_CASES)
def test_context_shapes_non_multiples_parity(
    device: str,
    impl: str,
    n_tokens: int,
    leaf_size: int,
    fanout: int,
    head_dim: int,
    c_rows: int,
    layout: str,
    chunk: int | None,
):
    """Forward & backward parity across N, leaf_size, fanout, head_dim, C, and token/leaf layouts."""
    torch.manual_seed(100 + n_tokens + head_dim + c_rows)
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, leaf_size, fanout, head_dim, layout=layout, dtype=torch.float32, device=device, seed=17
    )
    qh = torch.randn(tree.n_kv, c_rows, head_dim, device=device, dtype=torch.float32)
    cot = torch.randn(tree.n_kv, c_rows, head_dim, device=device, dtype=torch.float32)

    q_ref = qh.clone().requires_grad_(True)
    o_ref, sc_ref, ex_ref, _ = tree_attend(q_ref, tree, beams, impl="pages", chunk=chunk)
    (o_ref * cot).sum().backward()

    q_t = qh.clone().requires_grad_(True)
    o_t, sc_t, ex_t, _ = tree_attend(q_t, tree, beams, impl=impl, chunk=chunk)
    (o_t * cot).sum().backward()

    atol_o, atol_g = _dtype_tol(torch.float32)
    assert torch.equal(sc_t, sc_ref)
    assert torch.equal(ex_t, ex_ref)
    assert torch.allclose(o_t, o_ref, atol=atol_o, rtol=atol_o)
    assert torch.allclose(q_t.grad, q_ref.grad, atol=atol_g, rtol=atol_g)


_DTYPE_CASES = [
    (torch.float32, False),
    (torch.float16, False),
    (torch.float16, True),
    (torch.bfloat16, False),
    (torch.bfloat16, True),
]


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("dtype,q_matches_kv_dtype", _DTYPE_CASES)
def test_dtype_parity_fwd_bwd(device: str, impl: str, dtype: torch.dtype, q_matches_kv_dtype: bool):
    """Dtype parity (fp32, fp16, bf16) with tight per-dtype tolerances."""
    torch.manual_seed(202)
    n_tokens, leaf_size, fanout, head_dim, dv, c_rows = 255, 32, 4, 128, 96, 13
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, leaf_size, fanout, head_dim, dv=dv, layout="leaf", dtype=dtype, device=device, seed=29
    )
    q_dtype = dtype if q_matches_kv_dtype else torch.float32
    qh = torch.randn(tree.n_kv, c_rows, head_dim, device=device, dtype=q_dtype)
    cot = torch.randn(tree.n_kv, c_rows, dv, device=device, dtype=torch.float32)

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
    assert torch.allclose(q_t.grad.float(), q_ref.grad.float(), atol=atol_g, rtol=atol_g)


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("mode", ["fixed", "mass", "log", "head_hard", "head_soft"])
def test_budget_modes_fwd_bwd_parity(device: str, impl: str, mode: str):
    """All budget modes (fixed, mass, log, head hard, head soft_leaf_gate) match reference."""
    torch.manual_seed(303)
    h, n_tokens, c_rows, head_dim, dv = 2, 255, 17, 64, 48
    tree, _, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, dv=dv, layout="leaf", dtype=torch.float32, device=device, seed=31
    )
    q0 = torch.randn(h, c_rows, head_dim, device=device)
    w0 = torch.randn(h, head_dim, device=device) * 0.08
    b0 = torch.zeros(h, device=device)
    cot = torch.randn(h, c_rows, dv, device=device)

    def _run(target_impl: str):
        q = q0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        info = {}
        if mode == "fixed":
            beams = parse_gtree("gtree:tok:64").resolve(tree)
            budget = None
        elif mode == "mass":
            beams = parse_gtree("gtree:mass:0.85:128").resolve(tree)
            budget = RowBudget(mass=0.85)
        elif mode == "log":
            beams = parse_gtree("gtree:log:32:128").resolve(tree)
            budget = None
        else:
            beams = parse_gtree("gtree:head:32:128:128").resolve(tree)
            kr, bg = head_rows(q, w, b, 32.0, tree.leaf)
            pk = head_penalty_leaves(q, w, b, 32.0, tree.leaf)
            budget = RowBudget(k_real=kr, budget=bg, pen_k=pk, temp=0.5 if mode == "head_soft" else None)

        o, sc, ex, _ = tree_attend(q, tree, beams, impl=target_impl, budget=budget, info=info, chunk=7)
        loss = (o * cot).sum()
        if "tokens" in info:
            loss = loss + 0.02 * info["tokens"].sum()
        loss.backward()
        return o, sc, ex, info, q.grad, w.grad, b.grad

    o_r, sc_r, ex_r, info_r, gq_r, gw_r, gb_r = _run("pages")
    o_t, sc_t, ex_t, info_t, gq_t, gw_t, gb_t = _run(impl)

    assert torch.equal(sc_t, sc_r)
    assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gq_t, gq_r, atol=1e-4, rtol=1e-4)
    if mode in ("head_hard", "head_soft"):
        assert torch.equal(info_t["k"], info_r["k"])
        assert torch.allclose(info_t["expected"], info_r["expected"], atol=1e-4)
        assert torch.allclose(info_t["tokens"], info_r["tokens"], atol=1e-4)
        assert gw_t is not None and gb_t is not None
        assert torch.allclose(gw_t, gw_r, atol=1e-4, rtol=1e-4)
        assert torch.allclose(gb_t, gb_r, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("jensen_mode", ["jensen_logits", "jensen_select", "jensen_both"])
@pytest.mark.parametrize("separate_qlogit", [False, True])
def test_jensen_and_qlogit_parity(device: str, impl: str, jensen_mode: str, separate_qlogit: bool):
    """Jensen (var_k) summary corrections + optional separate qlogit match pages & split_ref."""
    torch.manual_seed(404)
    h, n_tokens, c_rows, head_dim = 2, 255, 13, 64
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, layout="leaf", dtype=torch.float32, device=device, var=True, seed=41
    )
    opts = GTreeOpts(
        jensen_logits=(jensen_mode in ("jensen_logits", "jensen_both")),
        jensen_select=(jensen_mode in ("jensen_select", "jensen_both")),
    )
    q0 = torch.randn(h, c_rows, head_dim, device=device)
    ql0 = torch.randn(h, c_rows, head_dim, device=device) if separate_qlogit else None
    cot = torch.randn(h, c_rows, head_dim, device=device)

    q_r = q0.clone().requires_grad_(True)
    ql_r = ql0.clone().requires_grad_(True) if ql0 is not None else None
    o_r, sc_r, ex_r, _ = tree_attend(q_r, tree, beams, impl="pages", opts=opts, qlogit=ql_r)
    (o_r * cot).sum().backward()

    q_t = q0.clone().requires_grad_(True)
    ql_t = ql0.clone().requires_grad_(True) if ql0 is not None else None
    o_t, sc_t, ex_t, _ = tree_attend(q_t, tree, beams, impl=impl, opts=opts, qlogit=ql_t)
    (o_t * cot).sum().backward()

    assert torch.equal(sc_t, sc_r)
    assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-4, rtol=1e-4)
    if separate_qlogit:
        assert torch.allclose(ql_t.grad, ql_r.grad, atol=1e-4, rtol=1e-4)
    else:
        assert torch.allclose(q_t.grad, q_r.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("budget_mode", ["fixed", "mass", "head_hard", "head_soft"])
def test_tree_attend_lse_exact_parity(device: str, impl: str, budget_mode: str):
    """Exact (out, lse) and combined out+lse backward parity (critical for Inkling2 Mini)."""
    torch.manual_seed(505)
    h, n_tokens, c_rows, head_dim, dv = 2, 255, 11, 64, 64
    tree, _, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, dv=dv, layout="leaf", dtype=torch.float32, device=device, seed=53
    )
    q0 = torch.randn(h, c_rows, head_dim, device=device)
    w0 = torch.randn(h, head_dim, device=device) * 0.08
    b0 = torch.zeros(h, device=device)
    cot_o = torch.randn(h, c_rows, dv, device=device)
    cot_l = torch.randn(h, c_rows, device=device)

    def _run(target_impl: str):
        q = q0.clone().requires_grad_(True)
        w = w0.clone().requires_grad_(True)
        b = b0.clone().requires_grad_(True)
        if budget_mode == "fixed":
            beams = parse_gtree("gtree:tok:64").resolve(tree)
            budget = None
        elif budget_mode == "mass":
            beams = parse_gtree("gtree:mass:0.85:128").resolve(tree)
            budget = RowBudget(mass=0.85)
        else:
            beams = parse_gtree("gtree:head:32:128:128").resolve(tree)
            kr, bg = head_rows(q, w, b, 32.0, tree.leaf)
            budget = RowBudget(k_real=kr, budget=bg, temp=0.5 if budget_mode == "head_soft" else None)

        o, lse, sc, ex = tree_attend_lse(q, tree, beams, impl=target_impl, budget=budget, chunk=5)
        ((o * cot_o).sum() + (lse * cot_l).sum()).backward()
        return o, lse, sc, ex, q.grad, w.grad, b.grad

    o_r, lse_r, sc_r, ex_r, gq_r, gw_r, gb_r = _run("gather")
    o_sr, lse_sr, sc_sr, ex_sr, gq_sr, gw_sr, gb_sr = _run("split_ref")
    o_t, lse_t, sc_t, ex_t, gq_t, gw_t, gb_t = _run(impl)

    assert torch.equal(sc_t, sc_r)
    if budget_mode == "head_soft":
        # gather counts all soft-gated slots in tvalid, whereas split_* and pages report active count
        assert torch.equal(ex_t, ex_sr)
    else:
        assert torch.equal(ex_t, ex_r)
    assert torch.allclose(o_t, o_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lse_t, lse_r, atol=1e-4, rtol=1e-4)
    assert torch.allclose(gq_t, gq_r, atol=1e-4, rtol=1e-4)
    if budget_mode == "head_soft":
        assert gw_t is not None and gb_t is not None
        assert torch.allclose(gw_t, gw_r, atol=1e-4, rtol=1e-4)
        assert torch.allclose(gb_t, gb_r, atol=1e-4, rtol=1e-4)
        assert torch.allclose(gw_t, gw_sr, atol=1e-5, rtol=1e-5)
        assert torch.allclose(gb_t, gb_sr, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("n_tokens", [255, 513])
def test_non_identity_page_table_indirection_parity(device: str, impl: str, n_tokens: int):
    """Shuffled/permuted SSD page_table slots in TieredLeafStore match ResidentLeafStore within 1e-5."""
    torch.manual_seed(606 + n_tokens)
    h, c_rows, head_dim, leaf_size = 2, 11, 64, 16
    tree, _, _, _ = _make_tree_and_beams(
        n_tokens, leaf_size, 4, head_dim, h=h, layout="leaf", dtype=torch.float32, device=device, tok_budget=64, seed=61
    )
    beams = parse_gtree("gtree:tok:64").resolve(tree)  # 4 leaves per query row
    n_leaves = int(tree.levels[0].count.shape[1])

    q0 = torch.randn(h, c_rows, head_dim, device=device)
    cot_o = torch.randn(h, c_rows, head_dim, device=device)
    cot_l = torch.randn(h, c_rows, device=device)

    q_res = q0.clone().requires_grad_(True)
    o_res, lse_res, sc_res, ex_res, _ = split_tree_attend(
        q_res, tree, beams, impl=impl, leaf_store=ResidentLeafStore(tree), return_lse=True, chunk=2
    )
    ((o_res * cot_o).sum() + (lse_res * cot_l).sum()).backward()

    # Build a TieredLeafStore whose cache capacity is smaller than n_leaves (but >= chunk * beams[-1] = 8)
    # and warm it up in reverse leaf order so `page_table` is strictly non-identity and evictions occur.
    cap = max(2 * beams[-1], n_leaves - 4)
    tiered = TieredLeafStore.from_tree(tree, cache_pages_per_head=cap, device=device)
    rev_leaves = torch.arange(n_leaves - 1, -1, -1, dtype=torch.int32, device=device)
    split_pt = cap
    tiered.resolve(rev_leaves[:split_pt].view(1, 1, -1).expand(h, 1, -1), collect_stats=False)
    if split_pt < n_leaves:
        tiered.resolve(rev_leaves[split_pt:].view(1, 1, -1).expand(h, 1, -1), collect_stats=False)

    # Confirm page_table actually contains non-identity mappings for resident leaves
    pt_valid_mask = tiered.page_table >= 0
    leaf_idx_grid = torch.arange(n_leaves, device=device, dtype=torch.int32)[None, :].expand(h, -1)
    assert bool((tiered.page_table[pt_valid_mask] != leaf_idx_grid[pt_valid_mask]).any()), (
        "Expected non-identity page_table slot assignment"
    )

    info = {}
    q_ssd = q0.clone().requires_grad_(True)
    o_ssd, lse_ssd, sc_ssd, ex_ssd, _ = split_tree_attend(
        q_ssd, tree, beams, impl=impl, leaf_store=tiered, return_lse=True, chunk=2, collect_io_stats=True, info=info
    )
    ((o_ssd * cot_o).sum() + (lse_ssd * cot_l).sum()).backward()

    assert torch.equal(sc_ssd, sc_res)
    assert torch.equal(ex_ssd, ex_res)
    assert torch.allclose(o_ssd, o_res, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_ssd, lse_res, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_ssd.grad, q_res.grad, atol=1e-5, rtol=1e-5)
    assert info["io_stats"].total_leaf_refs > 0


@pytest.mark.parametrize("device,impl", _active_targets())
def test_direct_worker_gradients_and_finite_diff(device: str, impl: str):
    """Direct Block 2 backward parity for (dQ, d_leaf_bias, d_sum_logits/d_sbias) + finite-diff check."""
    torch.manual_seed(707)
    h, n_tokens, c_rows, head_dim, dv = 2, 160, 7, 64, 48
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, dv=dv, layout="leaf", dtype=torch.float32, device=device, seed=71
    )
    meta = pack_tree_meta(tree)
    store = ResidentLeafStore(tree)
    scale = head_dim ** -0.5

    qh = torch.randn(h, c_rows, head_dim, device=device)
    with torch.no_grad():
        plan = block1_traverse_ref(qh, meta, beams, scale=scale)
        page_view = store.resolve(plan.leaf_ids, active=plan.leaf_active, collect_stats=False)

    leaf_bias_0 = torch.randn_like(plan.leaf_ids, dtype=torch.float32) * 0.2
    # sbias perturbation added to summary logits (matching soft_leaf_gate's log(1-g) path)
    sbias_0 = torch.where(plan.sum_valid, torch.randn_like(plan.sum_logits) * 0.2, torch.zeros_like(plan.sum_logits))
    sum_logits_base = plan.sum_logits.detach().clone()

    cot_o = torch.randn(h, c_rows, dv, device=device)
    cot_l = torch.randn(h, c_rows, device=device) * 0.3

    def _run_worker(target_impl: str, q_in: torch.Tensor, lb_in: torch.Tensor, sb_in: torch.Tensor):
        sl_in = sum_logits_base + sb_in
        # Recompute summary state with perturbed sum_logits for exact forward consistency
        masked = sl_in.detach().masked_fill(~plan.sum_valid, float("-inf"))
        any_v = plan.sum_valid.any(dim=-1)
        m_raw = masked.amax(dim=-1)
        safe_m = torch.where(any_v, m_raw, torch.zeros_like(m_raw))
        w = torch.where(plan.sum_valid, torch.exp(masked - safe_m[..., None]), torch.zeros_like(masked))
        hidx = torch.arange(h, device=device)[:, None, None]
        sv = meta.mean_v[hidx, plan.sum_gids.clamp_min(0).long()]
        s_state = SummaryState(
            m=torch.where(any_v, m_raw, torch.full_like(m_raw, float("-inf"))),
            l=w.sum(dim=-1),
            o=torch.einsum("hct,hctv->hcv", w, sv),
        )
        return _SplitLeafWorkerFn.apply(
            q_in,
            lb_in,
            sl_in,
            page_view,
            meta,
            plan.leaf_ids,
            None,
            plan.sum_gids,
            plan.sum_valid,
            s_state,
            scale,
            target_impl,
            True,   # need_d_sum_logits -> gives d_sbias!
            store,
        )

    # 1. Compare impl vs split_ref autograd
    q_r = qh.clone().requires_grad_(True)
    lb_r = leaf_bias_0.clone().requires_grad_(True)
    sb_r = sbias_0.clone().requires_grad_(True)
    o_r, lse_r = _run_worker("split_ref", q_r, lb_r, sb_r)
    ((o_r * cot_o).sum() + (lse_r * cot_l).sum()).backward()

    q_t = qh.clone().requires_grad_(True)
    lb_t = leaf_bias_0.clone().requires_grad_(True)
    sb_t = sbias_0.clone().requires_grad_(True)
    o_t, lse_t = _run_worker(impl, q_t, lb_t, sb_t)
    ((o_t * cot_o).sum() + (lse_t * cot_l).sum()).backward()

    assert torch.allclose(o_t, o_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_t, lse_r, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_t.grad, q_r.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lb_t.grad, lb_r.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(sb_t.grad, sb_r.grad, atol=1e-4, rtol=1e-4)

    # 2. Spot-check finite-difference gradients for dQ, d_leaf_bias, and d_sbias
    eps = 2e-3
    with torch.no_grad():
        def _loss(q_x, lb_x, sb_x):
            o_x, lse_x = _run_worker(impl, q_x, lb_x, sb_x)
            return float(((o_x * cot_o).sum() + (lse_x * cot_l).sum()).item())

        # Check dQ at 4 coordinates
        for coord in ((0, 0, 0), (0, 2, 17), (1, 3, 41), (1, 6, 63)):
            qp, qm = qh.clone(), qh.clone()
            qp[coord] += eps
            qm[coord] -= eps
            fd = (_loss(qp, leaf_bias_0, sbias_0) - _loss(qm, leaf_bias_0, sbias_0)) / (2 * eps)
            assert abs(fd - float(q_t.grad[coord])) < 5e-3

        # Check d_leaf_bias at 3 coordinates
        for coord in ((0, 0, 0), (0, 4, 2), (1, 6, 3)):
            lp, lm = leaf_bias_0.clone(), leaf_bias_0.clone()
            lp[coord] += eps
            lm[coord] -= eps
            fd = (_loss(qh, lp, sbias_0) - _loss(qh, lm, sbias_0)) / (2 * eps)
            assert abs(fd - float(lb_t.grad[coord])) < 5e-3

        # Check d_sbias at active summary coordinates
        nz = plan.sum_valid.nonzero(as_tuple=False)
        assert nz.numel() > 0
        for idx_row in range(min(3, nz.shape[0])):
            coord = tuple(int(x) for x in nz[idx_row].tolist())
            sp, sm = sbias_0.clone(), sbias_0.clone()
            sp[coord] += eps
            sm[coord] -= eps
            fd = (_loss(qh, leaf_bias_0, sp) - _loss(qh, leaf_bias_0, sm)) / (2 * eps)
            assert abs(fd - float(sb_t.grad[coord])) < 5e-3


@pytest.mark.parametrize("device,impl", _active_targets())
def test_zero_crash_stress_cases(device: str, impl: str):
    """Stress cases: C=1, beam > n_real_leaves, all-masked Block 2 worker, and changing budgets on cached GTree."""
    torch.manual_seed(808)
    h, n_tokens, head_dim = 2, 260, 64  # 260 / 16 = 17 real leaves, padded to p2 = 32 leaves!
    tree, _, keys, values = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, layout="leaf", dtype=torch.float32, device=device, seed=83
    )

    # 1. C = 1 single-query inference
    q1 = torch.randn(h, 1, head_dim, device=device)
    beams_small = parse_gtree("gtree:tok:32").resolve(tree)
    with torch.no_grad():
        o1, sc1, ex1, _ = split_tree_attend(q1, tree, beams_small, impl=impl)
        o1_ref, sc1_ref, ex1_ref, _ = tree_attend(q1, tree, beams_small, impl="pages")
    assert o1.shape == (h, 1, head_dim)
    assert torch.equal(sc1, sc1_ref)
    assert torch.equal(ex1, ex1_ref)
    assert torch.allclose(o1, o1_ref, atol=1e-4, rtol=1e-4)

    # 2. beam > n_real_leaves (full_beams keeps all 32 p2 slots > 17 real leaves, plus k_real > n_leaves)
    full_b = tree.full_beams()
    assert full_b[-1] == 32
    q_full = torch.randn(h, 5, head_dim, device=device, requires_grad=True)
    o_full, _, ex_full, _ = split_tree_attend(q_full, tree, full_b, impl=impl)
    o_exact = torch.nn.functional.scaled_dot_product_attention(q_full[None], keys[None], values[None])[0]
    assert bool((ex_full == n_tokens).all())
    assert torch.allclose(o_full, o_exact, atol=1e-4, rtol=1e-4)

    # k_real way larger than n_leaves (clamped safely)
    kr_over = torch.full((h, 5), 999.0, device=device)
    bg_over = kr_over * tree.leaf
    o_over, _, ex_over, _ = split_tree_attend(
        q_full.detach(), tree, full_b, impl=impl, budget=RowBudget(k_real=kr_over, budget=bg_over)
    )
    assert torch.allclose(o_over, o_exact, atol=1e-4, rtol=1e-4)

    # Exceeding check_beams raises ValueError cleanly without crashing
    with pytest.raises(ValueError):
        split_tree_attend(q1, tree, (full_b[0], full_b[1] + 5), impl=impl)

    # 3. All-masked Block 2 leaf worker (all leaf_active=False with valid summary state -> zero crash & exact parity)
    meta = pack_tree_meta(tree)
    store = ResidentLeafStore(tree)
    scale = head_dim ** -0.5
    with torch.no_grad():
        plan = block1_traverse_ref(q1, meta, beams_small, scale=scale)
        pv = store.resolve(plan.leaf_ids, active=None, collect_stats=False)
        all_false = torch.zeros_like(plan.leaf_ids, dtype=torch.bool)
        o_m_ref, lse_m_ref = _block2_leaf_worker_fwd_ref(
            q1, pv, plan.leaf_ids, all_false, None, plan.summary_state, scale
        )
        if impl == "split_cpu":
            o_m, lse_m = cpu_leaf_worker_fwd(q1, pv, plan.leaf_ids, all_false, None, plan.summary_state, scale)
        elif impl == "split_cuda":
            from gtree.backends.cuda_backend import cuda_leaf_worker_fwd
            o_m, lse_m = cuda_leaf_worker_fwd(q1, pv, plan.leaf_ids, all_false, None, plan.summary_state, scale)
        else:
            o_m, lse_m = o_m_ref, lse_m_ref
    assert torch.isfinite(o_m).all() and torch.isfinite(lse_m).all()
    assert torch.allclose(o_m, o_m_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_m, lse_m_ref, atol=1e-5, rtol=1e-5)

    # 4. Repeated calls with changing budgets on the SAME cached GTree (exercises _packed_meta cache)
    q_rep = torch.randn(h, 9, head_dim, device=device)
    configs = [
        (parse_gtree("gtree:tok:32").resolve(tree), None),
        (parse_gtree("gtree:tok:128").resolve(tree), None),
        (parse_gtree("gtree:mass:0.5:128").resolve(tree), RowBudget(mass=0.5)),
        (parse_gtree("gtree:mass:0.95:256").resolve(tree), RowBudget(mass=0.95)),
        (
            parse_gtree("gtree:head:32:128:128").resolve(tree),
            RowBudget(
                k_real=torch.full((h, 9), 2.5, device=device),
                budget=torch.full((h, 9), 40.0, device=device),
                temp=0.4,
            ),
        ),
    ]
    for b_cfg, b_obj in configs:
        o_c, sc_c, ex_c, _ = tree_attend(q_rep, tree, b_cfg, impl=impl, budget=b_obj)
        o_p, sc_p, ex_p, _ = tree_attend(q_rep, tree, b_cfg, impl="pages", budget=b_obj)
        assert torch.equal(sc_c, sc_p)
        assert torch.equal(ex_c, ex_p)
        assert torch.allclose(o_c, o_p, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device,impl", _active_targets())
def test_soft_leaf_gate_no_grad_parity(device: str, impl: str):
    """P0-3: soft_leaf_gate (budget.temp is not None) under torch.no_grad() matches split_ref & pages."""
    torch.manual_seed(901)
    h, n_tokens, c_rows, head_dim, dv = 2, 255, 13, 64, 48
    tree, _, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, dv=dv, layout="leaf", dtype=torch.float32, device=device, seed=91
    )
    beams = parse_gtree("gtree:head:32:128:128").resolve(tree)
    q = torch.randn(h, c_rows, head_dim, device=device)
    w = torch.randn(h, head_dim, device=device) * 0.1
    b = torch.zeros(h, device=device)
    kr, bg = head_rows(q, w, b, 32.0, tree.leaf)
    budget = RowBudget(k_real=kr, budget=bg, temp=0.5)

    with torch.no_grad():
        o_p, sc_p, ex_p, _ = tree_attend(q, tree, beams, impl="pages", budget=budget, chunk=5)
        o_sr, lse_sr, sc_sr, ex_sr = tree_attend_lse(q, tree, beams, impl="split_ref", budget=budget, chunk=5)
        o_t, lse_t, sc_t, ex_t = tree_attend_lse(q, tree, beams, impl=impl, budget=budget, chunk=5)

    assert torch.equal(sc_t, sc_p)
    assert torch.equal(ex_t, ex_p)
    assert torch.allclose(o_t, o_p, atol=1e-5, rtol=1e-5)
    assert torch.allclose(o_t, o_sr, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_t, lse_sr, atol=1e-5, rtol=1e-5)


def test_to_leaf_layout_multihead_noncontig_zero_copy_parity():
    """P0-4: H=4 non-contiguous to_leaf_layout views run zero-copy on split_cpu with exact parity."""
    from gtree.backends.cpu_backend import _make_page_desc

    torch.manual_seed(902)
    h, n_tokens, c_rows, head_dim, dv = 4, 255, 11, 64, 48
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, dv=dv, layout="leaf", dtype=torch.float32, device="cpu", seed=92
    )
    store = ResidentLeafStore(tree)
    q0 = torch.randn(h, c_rows, head_dim, dtype=torch.float32)
    cot_o = torch.randn(h, c_rows, dv, dtype=torch.float32)
    cot_l = torch.randn(h, c_rows, dtype=torch.float32)

    with torch.no_grad():
        plan = block1_traverse_ref(q0, pack_tree_meta(tree), beams, scale=head_dim ** -0.5)
        pv = store.resolve(plan.leaf_ids, active=plan.leaf_active, collect_stats=False)

    assert pv.keys_flat.is_contiguous() is False
    assert pv.values_flat.is_contiguous() is False
    assert pv.keys_pages is not None and pv.keys_pages.is_contiguous() is False
    assert pv.values_pages is not None and pv.values_pages.is_contiguous() is False

    desc, _keep = _make_page_desc(pv)
    assert desc.keys_flat == pv.keys_flat.data_ptr()
    assert desc.values_flat == pv.values_flat.data_ptr()
    assert desc.keys_pages == pv.keys_pages.data_ptr()
    assert desc.values_pages == pv.values_pages.data_ptr()
    assert desc.k_pages_head_stride == pv.keys_pages.stride(0)
    assert desc.v_pages_head_stride == pv.values_pages.stride(0)
    assert desc.k_flat_head_stride == pv.keys_flat.stride(0)
    assert desc.v_flat_head_stride == pv.values_flat.stride(0)

    q_ref = q0.clone().requires_grad_(True)
    o_ref, lse_ref, sc_ref, ex_ref, _ = split_tree_attend(
        q_ref, tree, beams, impl="split_ref", leaf_store=store, return_lse=True, chunk=5
    )
    ((o_ref * cot_o).sum() + (lse_ref * cot_l).sum()).backward()

    q_cpu = q0.clone().requires_grad_(True)
    o_cpu, lse_cpu, sc_cpu, ex_cpu, _ = split_tree_attend(
        q_cpu, tree, beams, impl="split_cpu", leaf_store=store, return_lse=True, chunk=5
    )
    ((o_cpu * cot_o).sum() + (lse_cpu * cot_l).sum()).backward()

    assert torch.equal(sc_cpu, sc_ref)
    assert torch.equal(ex_cpu, ex_ref)
    assert torch.allclose(o_cpu, o_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lse_cpu, lse_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_cpu.grad, q_ref.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("device,impl", _active_targets())
def test_tiered_leaf_store_collect_stats_false_and_backward(device: str, impl: str):
    """P1-5: TieredLeafStore.resolve(..., collect_stats=False) leaves cumulative_stats untouched (incl. backward)."""
    from dataclasses import asdict
    from gtree.leaf_store import PageIOStats

    torch.manual_seed(903)
    h, n_tokens, c_rows, head_dim = 2, 255, 8, 64
    tree, _, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, layout="leaf", dtype=torch.float32, device=device, tok_budget=64, seed=93
    )
    beams = parse_gtree("gtree:tok:64").resolve(tree)
    n_leaves = int(tree.levels[0].count.shape[1])
    cap = max(2 * beams[-1], n_leaves - 4)
    tiered = TieredLeafStore.from_tree(tree, cache_pages_per_head=cap, device=device)

    warmup_ids = torch.arange(cap, dtype=torch.int32, device=device).view(1, 1, -1).expand(h, 1, -1)
    tiered.resolve(warmup_ids, collect_stats=False)
    assert tiered.cumulative_stats == PageIOStats()

    q = torch.randn(h, c_rows, head_dim, device=device, requires_grad=True)
    cot_o = torch.randn(h, c_rows, head_dim, device=device)
    cot_l = torch.randn(h, c_rows, device=device)
    info = {}
    o, lse, _, _, _ = split_tree_attend(
        q, tree, beams, impl=impl, leaf_store=tiered, return_lse=True, chunk=2, collect_io_stats=True, info=info
    )
    snap_after_fwd = PageIOStats(**asdict(tiered.cumulative_stats))
    assert snap_after_fwd == info["io_stats"]
    assert snap_after_fwd.total_leaf_refs > 0

    ((o * cot_o).sum() + (lse * cot_l).sum()).backward()
    assert tiered.cumulative_stats == snap_after_fwd


@pytest.mark.parametrize("device,impl", _active_targets())
def test_tree_attend_lse_backward_lse_only(device: str, impl: str):
    """P1-6: lse.sum().backward() (d_out is None) succeeds and matches gather/split_ref; temp without k_real errors."""
    torch.manual_seed(904)
    h, n_tokens, c_rows, head_dim = 2, 255, 9, 64
    tree, beams, _, _ = _make_tree_and_beams(
        n_tokens, 16, 4, head_dim, h=h, layout="leaf", dtype=torch.float32, device=device, seed=94
    )
    q0 = torch.randn(h, c_rows, head_dim, device=device)

    q_g = q0.clone().requires_grad_(True)
    _, lse_g, _, _ = tree_attend_lse(q_g, tree, beams, impl="gather", chunk=5)
    lse_g.sum().backward()

    q_sr = q0.clone().requires_grad_(True)
    _, lse_sr, _, _ = tree_attend_lse(q_sr, tree, beams, impl="split_ref", chunk=5)
    lse_sr.sum().backward()

    q_t = q0.clone().requires_grad_(True)
    _, lse_t, _, _ = tree_attend_lse(q_t, tree, beams, impl=impl, chunk=5)
    lse_t.sum().backward()

    assert torch.allclose(lse_t, lse_g, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q_t.grad, q_g.grad, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q_t.grad, q_sr.grad, atol=1e-5, rtol=1e-5)

    with pytest.raises(ValueError, match="k_real"):
        tree_attend_lse(q0, tree, beams, impl=impl, budget=RowBudget(temp=0.5))


_CORRECTION_OPTS = {
    "A": GTreeOpts(jensen_logits=True, jensen_select=True),
    "A_logits": GTreeOpts(jensen_logits=True),
    "B8": GTreeOpts(vcorr_rank=8, vcorr_min_level=1),
    "B8L0": GTreeOpts(vcorr_rank=8, vcorr_min_level=0),
    "AB8": GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8, vcorr_min_level=1),
    "AB8L0": GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8, vcorr_min_level=0),
}


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("opt_name", list(_CORRECTION_OPTS))
@pytest.mark.parametrize("use_qlogit", [False, True])
def test_jensen_and_vcorr_full_parity_and_native_no_fallback(
    monkeypatch,
    device: str,
    impl: str,
    opt_name: str,
    use_qlogit: bool,
):
    """Fixes A+B: native split_ref/split_cpu/split_cuda match `pages` forward & backward with 0 fallbacks."""
    import gtree.split_engine as se

    opts = _CORRECTION_OPTS[opt_name]
    torch.manual_seed(1100 + hash(opt_name) % 97)
    h, n_tokens, c_rows, head_dim = 2, 255, 7, 64
    gen = torch.Generator(device="cpu").manual_seed(1101)
    # Anisotropic keys and correlated values so both Jensen (Fix A) and vcorr (Fix B) matter
    keys = (torch.randn(h, n_tokens, head_dim, generator=gen) * torch.linspace(0.5, 1.5, head_dim)).to(device)
    proj = torch.randn(head_dim, head_dim, generator=gen).to(device) * 0.5
    values = (keys @ proj + 0.3 * torch.randn(h, n_tokens, head_dim, generator=gen).to(device)).contiguous()
    tree = to_leaf_layout(
        build_tree(keys, values, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0, seed=77)
    )
    beams = parse_gtree("gtree:tok:64").resolve(tree)

    q0 = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32) * 0.7
    ql0 = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32) * 0.7 if use_qlogit else None
    cot = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32)

    q_ref = q0.clone().requires_grad_(not use_qlogit)
    ql_ref = ql0.clone().requires_grad_(True) if use_qlogit else None
    o_ref, sc_ref, ex_ref, _ = tree_attend(
        q_ref, tree, beams, impl="pages", chunk=4, opts=opts, qlogit=ql_ref
    )
    (o_ref * cot).sum().backward()

    if impl in ("split_cpu", "split_cuda"):
        def _forbid_ref(*_a, **_kw):
            raise AssertionError(f"{impl} fell back to block1_traverse_ref under {opt_name} use_qlogit={use_qlogit}")
        monkeypatch.setattr(se, "block1_traverse_ref", _forbid_ref)

    q_t = q0.clone().requires_grad_(not use_qlogit)
    ql_t = ql0.clone().requires_grad_(True) if use_qlogit else None
    o_t, sc_t, ex_t, _ = tree_attend(
        q_t, tree, beams, impl=impl, chunk=4, opts=opts, qlogit=ql_t
    )
    (o_t * cot).sum().backward()

    assert torch.equal(sc_t, sc_ref)
    assert torch.equal(ex_t, ex_ref)
    assert torch.allclose(o_t, o_ref, atol=1e-4, rtol=1e-4)
    if use_qlogit:
        assert torch.allclose(ql_t.grad, ql_ref.grad, atol=1e-4, rtol=1e-4)
    else:
        assert torch.allclose(q_t.grad, q_ref.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device,impl", _active_targets())
@pytest.mark.parametrize("budget_kind", ["mass", "head_hard", "head_soft"])
def test_jensen_and_vcorr_with_budgets_and_soft_gates(device: str, impl: str, budget_kind: str):
    """Fixes A+B with mass budget, hard head budget, and soft-gate head budget match `pages`."""
    opts = _CORRECTION_OPTS["AB8L0"]
    torch.manual_seed(1205)
    h, n_tokens, c_rows, head_dim = 2, 255, 6, 32
    gen = torch.Generator(device="cpu").manual_seed(1206)
    keys = (torch.randn(h, n_tokens, head_dim, generator=gen) * torch.linspace(0.6, 1.4, head_dim)).to(device)
    values = torch.randn(h, n_tokens, head_dim, generator=gen).to(device)
    tree = to_leaf_layout(
        build_tree(keys, values, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0, seed=88)
    )
    beams = parse_gtree("gtree:tok:80").resolve(tree)
    q0 = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32) * 0.6
    cot = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32)
    k0 = torch.full((h, c_rows), 2.4, device=device, dtype=torch.float32)

    if budget_kind == "mass":
        b_ref = RowBudget(mass=0.92)
        b_t = RowBudget(mass=0.92)
    elif budget_kind == "head_hard":
        b_ref = RowBudget(k_real=k0.clone(), budget=k0.clone() * tree.leaf)
        b_t = RowBudget(k_real=k0.clone(), budget=k0.clone() * tree.leaf)
    else:
        k_ref = k0.clone().requires_grad_(True)
        k_t = k0.clone().requires_grad_(True)
        b_ref = RowBudget(k_real=k_ref, budget=k0.clone() * tree.leaf, temp=0.5)
        b_t = RowBudget(k_real=k_t, budget=k0.clone() * tree.leaf, temp=0.5)

    q_ref = q0.clone().requires_grad_(True)
    o_ref, sc_ref, ex_ref, _ = tree_attend(q_ref, tree, beams, impl="pages", budget=b_ref, opts=opts, chunk=3)
    (o_ref * cot).sum().backward()

    q_t = q0.clone().requires_grad_(True)
    o_t, sc_t, ex_t, _ = tree_attend(q_t, tree, beams, impl=impl, budget=b_t, opts=opts, chunk=3)
    (o_t * cot).sum().backward()

    assert torch.equal(sc_t, sc_ref)
    assert torch.equal(ex_t, ex_ref)
    assert torch.allclose(o_t, o_ref, atol=1e-4, rtol=1e-4)
    assert torch.allclose(q_t.grad, q_ref.grad, atol=1e-4, rtol=1e-4)
    if budget_kind == "head_soft":
        assert torch.allclose(b_t.k_real.grad, b_ref.k_real.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device,impl", _active_targets())
def test_jensen_and_vcorr_finite_diff_gradcheck(device: str, impl: str):
    """Finite-difference gradient verification for native Fix A (Jensen) + Fix B (vcorr_rank)."""
    opts = GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=4, vcorr_min_level=0)
    torch.manual_seed(1301)
    h, n_tokens, c_rows, head_dim = 1, 96, 2, 16
    keys = (torch.randn(h, n_tokens, head_dim) * torch.linspace(0.5, 1.5, head_dim)).to(device)
    values = (keys @ torch.randn(head_dim, head_dim, device=device) * 0.4 + 0.2 * torch.randn(h, n_tokens, head_dim, device=device))
    tree = to_leaf_layout(
        build_tree(keys, values, leaf=8, fanout=4, var=True, vcorr_rank=4, vcorr_min_level=0, seed=55)
    )
    beams = parse_gtree("gtree:tok:16").resolve(tree)
    q0 = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32) * 0.5
    cot = torch.randn(h, c_rows, head_dim, device=device, dtype=torch.float32)

    q_t = q0.clone().requires_grad_(True)
    o_t, _, _, _ = tree_attend(q_t, tree, beams, impl=impl, opts=opts)
    (o_t * cot).sum().backward()
    analytic = q_t.grad.detach().clone()

    # Check a deterministic subset of query coordinates with central differences
    eps = 1e-3
    max_err = 0.0
    for c_i in range(c_rows):
        for d_i in range(0, head_dim, 3):
            qp = q0.clone()
            qm = q0.clone()
            qp[0, c_i, d_i] += eps
            qm[0, c_i, d_i] -= eps
            with torch.no_grad():
                lp = (tree_attend(qp, tree, beams, impl=impl, opts=opts)[0] * cot).sum()
                lm = (tree_attend(qm, tree, beams, impl=impl, opts=opts)[0] * cot).sum()
            fd = float((lp - lm) / (2.0 * eps))
            err = abs(float(analytic[0, c_i, d_i]) - fd)
            max_err = max(max_err, err)
    assert max_err < 2e-3, f"finite-diff mismatch for {impl}: max_err={max_err}"
