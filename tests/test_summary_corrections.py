"""Tests of the summary corrections (Fixes A and B; gtree.attend.GTreeOpts): the statistics that
build_tree stores (exact at full rank, against brute force), the second-order mass J and its clamp, the first-order value
correction and its clamp, the three implementations with the corrections on (outputs and gradients, the sdpa probe), the
statistics the trees must carry, and the defaults, which are bit for bit those of the earlier versions. CPU, fast."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from gtree import (
    GTreeOpts,
    auto_beams,
    build_tree,
    leaf_tree_from_store,
    to_leaf_layout,
    tree_attend,
    tree_read,
    tree_statistics,
    tree_storage,
)
from gtree import attend as gt_attend, tree as gt_tree
from gtree.budget import RowBudget

A_AND_B = GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8, vcorr_min_level=0)
OPTS = {
    "A": GTreeOpts(jensen_logits=True, jensen_select=True),
    "A_logits": GTreeOpts(jensen_logits=True),
    "B8": GTreeOpts(vcorr_rank=8, vcorr_min_level=1),
    "B8L0": GTreeOpts(vcorr_rank=8, vcorr_min_level=0),
    "AB8": GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8, vcorr_min_level=1),
    "AB8L0": A_AND_B,
}


def exact_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q [H, C, D], k [H, N, D], v [H, N, Dv]: softmax over all N keys of every row."""
    s = torch.einsum("hcd,hnd->hcn", q, k) * scale
    return torch.einsum("hcn,hnd->hcd", torch.softmax(s, dim=-1), v)


def random_kv(h: int, n: int, d: int, dv: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g) * torch.linspace(0.5, 1.5, d)  # anisotropic keys: the Jensen term matters
    v = torch.randn(h, n, d if dv is None else dv, generator=g)
    return k, v


def node_members(tree, j: int, head: int, m: int) -> torch.Tensor:
    """The token ids under node m of level j (bottom-up) of one KV head, from the leaf slots."""
    f = tree.fanout
    tok = tree.levels[0].tok[head, m * f ** j: (m + 1) * f ** j].reshape(-1)
    return tok[tok >= 0]


def brute_statistics(keys: torch.Tensor, values: torch.Tensor, members: torch.Tensor):
    """The statistics of one node from its members, from the definitions: mean key, mean value, per-dimension key variance,
    the value-key cross-covariance C = E[(v - vbar)(k - mu)^T] [Dv, D] and the largest |v - vbar|."""
    k, v = keys[members], values[members]
    mu, vbar = k.mean(0), v.mean(0)
    var = ((k - mu) ** 2).mean(0)
    cross = ((v - vbar)[:, :, None] * (k - mu)[:, None, :]).mean(0)
    rho = (v - vbar).norm(dim=-1).max()
    return mu, vbar, var, cross, rho


def gaussian_node(n: int, d: int, dv: int, seed: int = 0):
    """n iid Gaussian keys with a diagonal covariance and values linear in them (v = A k): the case where the second-order mass
    and the first-order value are exact. Returns (k [N, D], v [N, Dv], A [Dv, D], sd [D])."""
    g = torch.Generator().manual_seed(seed)
    sd = torch.linspace(0.4, 1.2, d)
    k = torch.randn(n, d, generator=g) * sd
    a = torch.randn(dv, d, generator=g) * 0.5
    return k, k @ a.T, a, sd


# ----------------------------------------------------------------------------------------------- defaults are unchanged


def test_the_defaults_build_the_same_tree_and_read_the_same_bits():
    k, v = random_kv(2, 700, 8, dv=6, seed=1)
    plain = build_tree(k, v, leaf=16, fanout=4)
    stats = build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=6, vcorr_min_level=0)
    assert all(lv.var_k is None and lv.vc_p is None and lv.vradius is None for lv in plain.levels)
    assert tree_statistics(plain) == {"var": False, "vcorr_rank": 0, "vcorr_min_level": 1}
    assert tree_storage(plain)["stats"] == 0 and tree_storage(plain)["vc_gram"] == 0
    for a, b in zip(plain.levels, stats.levels):  # the statistics are extra: the summaries are the same bits
        assert torch.equal(a.mean_k, b.mean_k) and torch.equal(a.mean_v, b.mean_v)
        assert torch.equal(a.count, b.count) and torch.equal(a.radius, b.radius)
    q = torch.randn(2, 9, 8, generator=torch.Generator().manual_seed(2))
    beams = auto_beams(plain, 0.2)
    for impl in ("gather", "dense", "sdpa"):
        ref = tree_attend(q, plain, beams, impl=impl)
        for opts in (None, GTreeOpts()):  # the inactive options run the default traversal
            got = tree_attend(q, plain, beams, impl=impl, opts=opts)
            assert all(torch.equal(x, y) for x, y in zip(ref[:3], got[:3])), (impl, opts)


# ------------------------------------------------------------------------------------------------ the statistics of build


@pytest.mark.parametrize("h,n,d,dv,leaf,fan", [(2, 300, 6, 4, 16, 4), (1, 77, 4, 4, 8, 2), (2, 40, 3, 5, 4, 3)])
def test_build_statistics_are_exact_against_brute_force_at_full_rank(h, n, d, dv, leaf, fan):
    """Every node of every level: the key variance and the value-key cross-covariance (its factors at the full rank
    min(D, Dv), so exact), against the definitions on its members. The value radius is an upper bound above the leaves
    and exact on them."""
    k, v = random_kv(h, n, d, dv=dv, seed=n)
    tree = build_tree(k, v, leaf=leaf, fanout=fan, var=True, vcorr_rank=min(d, dv), vcorr_min_level=0)
    assert tree_statistics(tree) == {"var": True, "vcorr_rank": min(d, dv), "vcorr_min_level": 0}
    checked = 0
    for j, lv in enumerate(tree.levels):
        for head in range(h):
            for m in range(lv.count.shape[1]):
                members = node_members(tree, j, head, m)
                if members.numel() == 0:
                    continue
                mu, vbar, var, cross, rho = brute_statistics(k[head], v[head], members)
                assert torch.allclose(lv.var_k[head, m], var, atol=1e-5), (j, m)
                recon = lv.vc_p[head, m] @ lv.vc_w[head, m].T
                assert torch.allclose(recon, cross, atol=1e-5), (j, m, float((recon - cross).abs().max()))
                assert float(lv.vradius[head, m]) >= float(rho) - 1e-5, (j, m)  # an upper bound
                if j == 0:
                    assert float(lv.vradius[head, m]) == pytest.approx(float(rho), abs=1e-5)  # exact on the leaves
                checked += 1
    assert checked > 0


def test_low_rank_factors_are_near_the_optimal_truncation():
    """The randomised range finder with 4 power iterations: the rank-r error is within a few per cent of the optimal (the
    Eckart-Young) error on a matrix with a decaying spectrum, and exact at the full rank."""
    g = torch.Generator().manual_seed(5)
    u = torch.linalg.qr(torch.randn(2, 3, 32, 12, generator=g)).Q
    w = torch.linalg.qr(torch.randn(2, 3, 16, 12, generator=g)).Q
    spectrum = torch.tensor([2.0 ** -i for i in range(12)])
    c = (u * spectrum) @ w.transpose(-1, -2)  # [2, 3, 32, 16] with singular values 2^-i
    for rank in (2, 4, 8):
        p, wt = gt_tree._low_rank(c, rank, torch.Generator().manual_seed(1))
        err = (c - p @ wt.transpose(-1, -2)).flatten(-2).norm(dim=-1)
        best = torch.linalg.svdvals(c)[..., rank:].norm(dim=-1)
        assert bool((err <= 1.05 * best + 1e-6).all()), rank
    p, wt = gt_tree._low_rank(c, 16, torch.Generator().manual_seed(1))
    assert torch.allclose(p @ wt.transpose(-1, -2), c, atol=1e-5)


def test_the_upper_levels_keep_their_factors_whatever_the_minimum_level():
    """The sketch of a level is drawn from its own seed: its factors do not depend on the other levels or on vcorr_min_level."""
    k, v = random_kv(2, 1000, 8, dv=6, seed=3)
    low = build_tree(k, v, leaf=16, fanout=4, vcorr_rank=4, vcorr_min_level=0)
    high = build_tree(k, v, leaf=16, fanout=4, vcorr_rank=4, vcorr_min_level=1)
    assert low.levels[0].vc_p is not None and high.levels[0].vc_p is None and high.levels[0].vradius is None
    assert tree_statistics(high) == {"var": False, "vcorr_rank": 4, "vcorr_min_level": 1}
    for j in range(1, low.depth):
        assert torch.equal(low.levels[j].vc_p, high.levels[j].vc_p) and torch.equal(low.levels[j].vc_w, high.levels[j].vc_w)


def test_the_build_refuses_bad_ranks_and_levels():
    k, v = random_kv(1, 50, 4, dv=3, seed=0)
    with pytest.raises(ValueError, match="exceeds"):
        build_tree(k, v, leaf=8, fanout=2, vcorr_rank=4)  # min(D, Dv) = 3
    with pytest.raises(ValueError, match="at least 0"):
        build_tree(k, v, leaf=8, fanout=2, vcorr_rank=-1)
    with pytest.raises(ValueError, match="at least 0"):
        build_tree(k, v, leaf=8, fanout=2, vcorr_min_level=-1)
    with pytest.raises(ValueError):
        GTreeOpts(vcorr_rank=-2)


# -------------------------------------------------------------------------------- the second-order mass (Fix A)


def test_the_second_order_mass_is_the_clamped_quadratic_term():
    """J = min(0.5 b^2 sum_d q_d^2 var_d, b |q| r) against the formula on every node, the clamp below the hard bound of the node
    (b (q.mu + |q| r) + log n holds for every member), and J >= 0."""
    k, v = random_kv(1, 200, 6, dv=3, seed=4)
    tree = build_tree(k, v, leaf=10, fanout=4, var=True)
    scale = 6 ** -0.5
    q = torch.randn(1, 5, 6, generator=torch.Generator().manual_seed(7)) * torch.tensor([0.2, 1.0, 3.0, 8.0, 30.0])[:, None]
    for lv in tree.levels:
        j_term = gt_attend._jensen(q, lv, scale)
        quad = 0.5 * scale * scale * torch.einsum("hcd,hmd->hcm", q * q, lv.var_k)
        reach = scale * q.norm(dim=-1)[..., None] * lv.radius[:, None, :]
        assert torch.allclose(j_term, torch.minimum(quad, reach), atol=1e-6)
        assert bool((j_term >= 0).all()) and bool((j_term <= reach + 1e-6).all())
    # the hard bound: the log mass of a node is at most log n + scale (q.mu + |q| r), with the node's own statistics
    leaf = tree.levels[0]
    for m in range(leaf.count.shape[1]):
        members = node_members(tree, 0, 0, m)
        if members.numel() == 0:
            continue
        logmass = torch.logsumexp(scale * (k[0, members] @ q[0].T), dim=0)  # [C]
        bound = math.log(members.numel()) + scale * (q[0] @ leaf.mean_k[0, m]) + scale * q[0].norm(dim=-1) * leaf.radius[0, m]
        assert bool((logmass <= bound + 1e-4).all()), m
        jm = gt_attend._jensen(q, leaf, scale)[0, :, m]
        assert bool((logmass >= math.log(members.numel()) + scale * (q[0] @ leaf.mean_k[0, m]) - 1e-4).all())  # Jensen
        assert bool((jm >= 0).all())


def test_the_second_order_mass_is_exact_for_gaussian_keys_and_the_value_correction_completes_it():
    """Node of n iid Gaussian keys (diagonal covariance) with values linear in them: the log mass of the node is log n + scale
    q.mu + J up to the sampling error, while without J it is off by the second cumulant; the mean value is vbar + scale C q,
    which the correction gives (without it the mean is off by the whole first-order term)."""
    d, dv, n = 8, 4, 40000
    k, v, a, sd = gaussian_node(n, d, dv, seed=1)
    scale = d ** -0.5
    tree = build_tree(k[None], v[None], leaf=n, fanout=2, var=True, vcorr_rank=dv, vcorr_min_level=0)
    lv = tree.levels[0]
    assert tree.depth == 1 and lv.count[0, 0] == n
    q = torch.randn(d, generator=torch.Generator().manual_seed(3))
    s = scale * (k @ q)
    logz = torch.logsumexp(s, 0) - math.log(n)
    base = scale * (q @ lv.mean_k[0, 0])
    j_term = gt_attend._jensen(q[None, None], lv, scale)[0, 0, 0]
    assert float(j_term) > 0.1  # the second cumulant is large here: the test means something
    assert abs(float(logz - base - j_term)) < 0.01
    assert abs(float(logz - base)) > 0.2
    w = torch.softmax(s, 0)
    exact_mean = (w[:, None] * v).sum(0)
    corr = scale * (lv.vc_p[0, 0] @ (lv.vc_w[0, 0].T @ q))
    with_corr = lv.mean_v[0, 0] + corr
    assert float((exact_mean - with_corr).norm()) < 0.02 * float(exact_mean.norm() + 1)
    assert float((exact_mean - lv.mean_v[0, 0]).norm()) > 0.2


def test_the_summary_error_of_a_summary_term_shrinks_with_the_corrections_on_random_keys():
    """On random anisotropic keys, the output error of the upper summaries falls with A and with B, and falls most with both."""
    k, v = random_kv(2, 2048, 16, dv=8, seed=11)
    tree = build_tree(k, v, leaf=256, fanout=2, var=True, vcorr_rank=8, vcorr_min_level=0)
    q = torch.randn(2, 12, 16, generator=torch.Generator().manual_seed(12))
    ref = exact_attention(q, k, v, 16 ** -0.5)
    beams = (1, 2, 4)[: tree.depth] if tree.depth == 3 else (1,) * tree.depth
    errs = {}
    for name, opts in (("base", None), ("A", OPTS["A"]), ("B8", OPTS["B8"]), ("AB8", OPTS["AB8"])):
        out, _, _, _ = tree_attend(q, tree, beams, opts=opts)
        errs[name] = float((out - ref).norm() / ref.norm())
    assert errs["AB8"] < errs["base"] and errs["B8"] < errs["base"]
    assert errs["AB8"] <= min(errs["A"], errs["B8"]) + 1e-3


# ----------------------------------------------------------------------------- the value correction (Fix B): accuracy


def test_the_first_order_value_correction_error_shrinks_quadratically_in_the_query_scale():
    """Nonlinear values (no linearity assumed): the softmax-weighted mean of a node is vbar + scale C q up to second order in
    the query, so halving the query scale cuts the error by about four."""
    d, dv, n = 8, 4, 40000
    g = torch.Generator().manual_seed(1)
    k = torch.randn(n, d, generator=g) * 0.8
    w_mat = torch.randn(d, dv, generator=g) * 0.5
    v = torch.tanh(k @ w_mat) + 0.3 * k[:, :dv] ** 2
    tree = build_tree(k[None], v[None], leaf=n, fanout=2, var=True, vcorr_rank=min(d, dv), vcorr_min_level=0)
    lv = tree.levels[0]
    scale = d ** -0.5
    q0 = torch.randn(d, generator=torch.Generator().manual_seed(2))
    errs = []
    for t in (0.5, 0.25, 0.125):
        q = q0 * t
        exact = (torch.softmax(scale * (k @ q), 0)[:, None] * v).sum(0)
        approx = lv.mean_v[0, 0] + scale * (lv.vc_p[0, 0] @ (lv.vc_w[0, 0].T @ q))
        errs.append(float((exact - approx).norm()))
    assert errs[1] < errs[0] / 2.5 and errs[2] < errs[1] / 2.5, errs


def test_the_value_correction_is_clamped_to_the_value_radius():
    """The correction of every node is at most its value radius, however large the query, and it is the unclamped term when the
    query is small."""
    k, v = random_kv(2, 600, 8, dv=5, seed=21)
    tree = build_tree(k, v, leaf=16, fanout=4, vcorr_rank=5, vcorr_min_level=0)
    scale = 8 ** -0.5
    for amp in (1e-3, 1.0, 1e4):
        q = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(4)) * amp
        for j in range(tree.depth):
            vc = gt_attend._vc_level(tree, j, 5)
            t, fac = gt_attend._vcorr_factors(q, vc, scale)
            delta = scale * fac[..., None] * torch.einsum("hcmr,hmvr->hcmv", t, vc.p)
            assert bool((delta.norm(dim=-1) <= vc.rho[:, None, :] + 1e-4).all()), (amp, j)
            raw = scale * torch.einsum("hcmr,hmvr->hcmv", t, vc.p)
            if amp < 1e-2:
                assert torch.allclose(delta, raw, atol=1e-7)  # not clamped: the unclamped correction


def test_more_rank_gives_a_better_summary_value_on_gaussian_nodes():
    """The rank-r value correction of one node: the error of its summary value falls as r grows, and the full rank is exact
    (the value is then the softmax-weighted mean up to the second order)."""
    d, dv, n = 8, 6, 30000
    k = torch.randn(n, d, generator=torch.Generator().manual_seed(8))
    w_mat = torch.randn(d, dv, generator=torch.Generator().manual_seed(9))
    v = torch.tanh(k @ w_mat)
    scale = d ** -0.5
    q = torch.randn(d, generator=torch.Generator().manual_seed(10)) * 0.5
    exact = (torch.softmax(scale * (k @ q), 0)[:, None] * v).sum(0)
    full = build_tree(k[None], v[None], leaf=n, fanout=2, vcorr_rank=dv, vcorr_min_level=0)
    lv = full.levels[0]
    errs = []
    for r in (0, 2, 4, 6):
        approx = lv.mean_v[0, 0] + (scale * (lv.vc_p[0, 0][:, :r] @ (lv.vc_w[0, 0][:, :r].T @ q)) if r else 0.0)
        errs.append(float((exact - approx).norm()))
    assert errs[0] > errs[1] > errs[2] >= errs[3] - 1e-4, errs


# ---------------------------------------------------------- the implementations, exactness, and the probe (sdpa)


@pytest.mark.parametrize("name", list(OPTS))
@pytest.mark.parametrize("h,n,d,dv,leaf,fan,c", [(2, 1000, 16, 16, 64, 4, 7), (2, 300, 8, 6, 16, 4, 9),
                                                 (1, 77, 4, 4, 8, 2, 3)])
def test_the_implementations_agree_with_the_corrections_on(name, h, n, d, dv, leaf, fan, c):
    """Gather, dense and sdpa give the same output and the same gradients to the queries, with the corrections on, for
    the beams of several read sizes and the full beams (the probe column of sdpa and the probe-free dense form agree)."""
    rank = min(8, d, dv)  # the tree's factors: the largest rank these dimensions allow, and the options use at most that
    opts = replace(OPTS[name], vcorr_rank=min(OPTS[name].vcorr_rank, rank))
    k, v = random_kv(h, n, d, dv=dv, seed=n + 3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan, var=True, vcorr_rank=rank, vcorr_min_level=0)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n))
    cot = torch.randn(h, c, dv, generator=torch.Generator().manual_seed(n + 5))
    for beams in [auto_beams(tree, 0.05), auto_beams(tree, 0.4), (1,) * tree.depth, tree.full_beams()]:
        res = {}
        for impl in ("gather", "dense", "sdpa"):
            qq = q.clone().requires_grad_(True)
            out, sc, ex, _ = tree_attend(qq, tree, beams, impl=impl, opts=opts, chunk=3)
            (out * cot).sum().backward()
            res[impl] = (out.detach(), sc, ex, qq.grad)
        for impl in ("dense", "sdpa"):
            assert torch.equal(res[impl][1], res["gather"][1]) and torch.equal(res[impl][2], res["gather"][2])
            assert float((res[impl][0] - res["gather"][0]).abs().max()) < 1e-5, (impl, beams)
            assert float((res[impl][3] - res["gather"][3]).abs().max()) < 1e-5, (impl, beams)


def test_full_beams_are_exact_attention_with_the_corrections_on():
    """Every node kept: the summaries are not used, so A and B change nothing and the output is exact attention."""
    k, v = random_kv(2, 1000, 16, dv=16, seed=31)
    tree = build_tree(k, v, leaf=64, fanout=16, var=True, vcorr_rank=16, vcorr_min_level=0)
    q = torch.randn(2, 6, 16, generator=torch.Generator().manual_seed(32))
    ref = exact_attention(q, k, v, 16 ** -0.5)
    for opts in (A_AND_B, OPTS["AB8"], OPTS["B8L0"]):
        for impl in ("gather", "dense", "sdpa"):
            out, _, exact, _ = tree_attend(q, tree, tree.full_beams(), impl=impl, opts=opts)
            assert torch.allclose(out, ref, atol=1e-5), (impl, opts)
            assert torch.equal(exact, torch.full_like(exact, 1000))


def test_the_corrections_work_with_the_soft_head_leaves_on_dense_and_sdpa():
    """The head's soft leaves (training) with the corrections: dense and sdpa agree on the output and the gradient to the
    queries and to the budget's k (the soft gates reach the head, the probe reaches nothing else)."""
    k, v = random_kv(2, 800, 8, dv=8, seed=41)
    tree = build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0)
    beams = tree.full_beams()
    res = {}
    for impl in ("dense", "sdpa"):
        q = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(42)).requires_grad_(True)
        kr = torch.full((2, 5), 6.0, requires_grad=True)
        budget = RowBudget(k_real=kr, budget=kr * tree.leaf, temp=1.0, pen_k=kr)
        out, _, _, _ = tree_attend(q, tree, beams, impl=impl, budget=budget, opts=A_AND_B)
        (out.sin()).sum().backward()
        res[impl] = (out.detach(), q.grad.detach(), kr.grad.detach())
    for a, b in zip(res["dense"], res["sdpa"]):
        assert float((a - b).abs().max()) < 1e-5


def test_sdpa_probe_constants_hold_a_zero_key_row_and_a_one_only_on_the_probe_column():
    k, v = random_kv(2, 300, 8, dv=6, seed=51)
    tree = build_tree(k, v, leaf=16, fanout=4, vcorr_rank=6, vcorr_min_level=0)
    base = gt_tree._sdpa_consts(tree, torch.float32)
    probe = gt_tree._sdpa_probe(tree, base)
    used = base.n_tok + base.m
    assert probe.keys.shape[1] >= used + 1 and probe.keys.shape[1] % gt_tree.SDPA_ALIGN == 0
    assert probe.values.shape[-1] % gt_tree.PROBE_ALIGN == 0 and probe.values.shape[-1] >= 6 + 1
    assert torch.equal(probe.keys[:, :used], base.keys[:, :used]) and float(probe.keys[:, used:].abs().sum()) == 0.0
    assert torch.equal(probe.values[:, :used, :6], base.values[:, :used, :6])  # the values of the tokens and the means
    assert bool((probe.values[:, :used, 6] == 0).all()) and bool((probe.values[:, used, 6] == 1).all())  # the probe column
    assert bool((probe.values[:, used, 7:] == 0).all()) and bool((probe.values[:, used + 1:] == 0).all())
    assert gt_tree._sdpa_probe(tree, base) is probe  # built once per tree and dtype


# ---------------------------------------------------------------------------------------- the statistics a tree needs


def test_the_options_refuse_a_tree_without_their_statistics():
    k, v = random_kv(1, 200, 8, dv=6, seed=61)
    plain = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(1, 3, 8, generator=torch.Generator().manual_seed(62))
    beams = auto_beams(plain, 0.3)
    jensen = GTreeOpts(jensen_logits=True, jensen_select=True)
    with pytest.raises(ValueError, match="var=True"):
        tree_attend(q, plain, beams, opts=jensen)
    with pytest.raises(ValueError, match="var=True"):
        tree_read(q, plain, beams, opts=jensen)
    with pytest.raises(ValueError, match="vcorr_rank"):
        tree_attend(q, plain, beams, opts=GTreeOpts(vcorr_rank=4))
    upper = build_tree(k, v, leaf=16, fanout=4, vcorr_rank=4, vcorr_min_level=1)
    with pytest.raises(ValueError, match="vcorr_rank"):
        tree_attend(q, upper, beams, opts=GTreeOpts(vcorr_rank=4, vcorr_min_level=0))  # the leaves have no factors
    with pytest.raises(ValueError, match="vcorr_rank"):
        tree_attend(q, upper, beams, opts=GTreeOpts(vcorr_rank=8, vcorr_min_level=1))  # fewer factors than the rank asks
    tree_attend(q, upper, beams, opts=GTreeOpts(vcorr_rank=4, vcorr_min_level=1))  # the upper levels are enough
    tree_read(q, upper, beams, opts=GTreeOpts(vcorr_rank=4, vcorr_min_level=1))


def test_the_statistics_are_stored_on_the_tree_and_counted_in_the_storage():
    k, v = random_kv(2, 500, 8, dv=8, seed=71)
    tree = build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0)
    assert tree_statistics(tree) == {"var": True, "vcorr_rank": 8, "vcorr_min_level": 0}
    expected = sum(t.numel() * t.element_size() for lv in tree.levels
                   for t in (lv.var_k, lv.vc_p, lv.vc_w, lv.vradius))
    before = tree_storage(tree)
    assert before["stats"] == expected and before["stats_fp16"] == expected // 2
    q = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(72))
    tree_attend(q, tree, auto_beams(tree, 0.3), opts=OPTS["AB8L0"])
    gram = tree_storage(tree)["vc_gram"]
    assert gram > 0 and tree.vc_gram  # cached once per (level, rank)
    assert tree_storage(tree)["stats"] == expected


def test_the_leaf_layout_and_its_stores_keep_the_statistics():
    k, v = random_kv(2, 700, 8, dv=8, seed=81)
    tree = build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0)
    lt = to_leaf_layout(tree)
    assert tree_statistics(lt) == tree_statistics(tree)
    for a, b in zip(tree.levels, lt.levels):
        assert torch.equal(a.var_k, b.var_k) and torch.equal(a.vc_p, b.vc_p) and torch.equal(a.vradius, b.vradius)
    q = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(82))
    beams = auto_beams(tree, 0.25)
    for impl in ("gather", "dense", "sdpa"):
        a = tree_attend(q, tree, beams, impl=impl, opts=A_AND_B)[0]
        b = tree_attend(q, lt, beams, impl=impl, opts=A_AND_B)[0]
        assert float((a - b).abs().max()) < 1e-5, impl
    # the store round trip used by the context cache: the statistics go in as levels, the store as arrays
    store = gt_tree._sdpa_consts(lt, lt.keys.dtype)
    levels = [type(lv)(**{f: getattr(lv, f) for f in ("mean_k", "mean_v", "count", "radius", "tok", "var_k", "vc_p", "vc_w",
                                                      "vradius")}) for lv in lt.levels]
    back = leaf_tree_from_store(levels, store.keys, store.values, n=lt.n_tokens, leaf=lt.leaf, fanout=lt.fanout,
                                order=lt.order)
    assert tree_statistics(back) == tree_statistics(tree)
    assert float((tree_attend(q, back, beams, opts=A_AND_B)[0] - tree_attend(q, lt, beams, opts=A_AND_B)[0]).abs().max()) < 1e-6


def test_a_store_with_statistics_of_the_wrong_shape_is_refused():
    k, v = random_kv(2, 300, 8, dv=6, seed=91)
    lt = to_leaf_layout(build_tree(k, v, leaf=16, fanout=4, var=True))
    levels = [type(lv)(**{f: getattr(lv, f) for f in ("mean_k", "mean_v", "count", "radius", "tok", "var_k")})
              for lv in lt.levels]
    levels[1].var_k = levels[1].var_k[:, :-1]  # one node short
    store = gt_tree._sdpa_consts(lt, lt.keys.dtype)
    with pytest.raises(ValueError, match="does not fit"):
        leaf_tree_from_store(levels, store.keys, store.values, n=lt.n_tokens, leaf=lt.leaf, fanout=lt.fanout, order=lt.order)


def test_a_zero_correction_and_a_vanishing_query_give_the_plain_summary_and_the_plain_mass():
    """A zero query: J = 0 and the correction is 0, so the summaries are the plain ones (their logits are log count, their
    values the means), and the corrected output equals the plain output."""
    k, v = random_kv(2, 400, 8, dv=8, seed=101)
    tree = build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=8, vcorr_min_level=0)
    q = torch.zeros(2, 3, 8)
    beams = auto_beams(tree, 0.2)
    plain = tree_attend(q, build_tree(k, v, leaf=16, fanout=4), beams)[0]
    got = tree_attend(q, tree, beams, opts=A_AND_B)[0]
    assert float((got - plain).abs().max()) < 1e-5
