"""Tests for gtree.budget and gtree.spec: the dynamic read budgets (the mass, log and head rules, the soft leaf gates, the
read penalties) with their reference checks, and the beam and token-budget specification of the gtree modes. CPU, fast."""

from __future__ import annotations

import math

import pytest
import torch

from gtree import (
    GTree,
    RowBudget,
    auto_beams,
    build_tree,
    check_beams,
    clamp_down_ste,
    clamp_up_ste,
    head_penalty_leaves,
    head_rows,
    head_width,
    log_budget,
    mass_keep,
    parse_gtree,
    read_penalty,
    soft_leaf_gate,
    tok_beams,
    token_reads,
    tree_attend,
    tree_read,
)
from gtree import spec as gt_spec


def exact_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q [H, C, D], k [H, N, D], v [H, N, Dv]: softmax over all N keys of every row."""
    s = torch.einsum("hcd,hnd->hcn", q, k) * scale
    return torch.einsum("hcn,hnd->hcd", torch.softmax(s, dim=-1), v)


def random_kv(h: int, n: int, d: int, dv: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g)
    v = torch.randn(h, n, d if dv is None else dv, generator=g)
    return k, v


def test_beams_are_checked_against_the_tree_depth_and_widths():
    k, v = random_kv(1, 1024, 8, seed=1)
    tree = build_tree(k, v, leaf=16, fanout=4)  # 64 leaves, 16 level-1 nodes, 4 top nodes -> depth 3
    assert tree.depth == 3 and tree.full_beams() == (4, 16, 64)
    assert check_beams(tree, (2, 8, 32)) == (2, 8, 32)
    with pytest.raises(ValueError, match="depth"):
        check_beams(tree, (2, 32))
    with pytest.raises(ValueError, match="exceeds"):
        check_beams(tree, (5, 8, 32))
    with pytest.raises(ValueError, match="exceeds"):
        check_beams(tree, (2, 9, 32))
    fb = auto_beams(tree, 0.25)
    assert len(fb) == tree.depth and all(1 <= b <= cap for b, cap in zip(fb, tree.full_beams()))
    assert fb[-1] * tree.leaf <= 0.25 * tree.n_tokens + tree.leaf  # the leaf beam is about the fraction of N


# -------------------------------------------------------------------------------- gtree:tok:T (exact-token budget)


def test_tok_beams_read_about_the_budget_at_any_context_length_and_depth():
    """gtree:tok:T reads about T exact tokens at N = 4096, 16384 and 33000 (leaf 64, fanout 16). The trees of these
    lengths have depths 2, 2 and 3, and the beams of every level change with the depth, not the leaf beam."""
    depths = {}
    for n in (4096, 16384, 33000):
        k, v = random_kv(1, n, 8, seed=n)
        tree = build_tree(k, v, leaf=64, fanout=16)
        depths[n] = tree.depth
        q = torch.randn(1, 1, 8, generator=torch.Generator().manual_seed(n))
        for t in (256, 832, 2048):
            beams = tok_beams(tree, t)
            assert len(beams) == tree.depth
            assert beams[-1] == min(round(t / tree.leaf), tree.full_beams()[-1])
            _, _, exact, _ = tree_attend(q, tree, beams)
            assert abs(int(exact[0, 0]) - t) <= tree.leaf  # whole leaves, up to the partial tail leaf
    assert depths == {4096: 2, 16384: 2, 33000: 3}


def test_tok_budget_beyond_the_context_reads_every_leaf_and_equals_exact_attention():
    k, v = random_kv(2, 1000, 8, seed=9)
    tree = build_tree(k, v, leaf=16, fanout=4)  # 63 real leaves, 64 with the padding
    assert tok_beams(tree, 2000) == tree.full_beams() and tok_beams(tree, 10**9) == tree.full_beams()
    assert tok_beams(tree, 1000) == (4, 16, 62)  # round(1000 / 16) = 62 leaves: about the budget, not the whole context
    q = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(9))
    out, _, exact, _ = tree_attend(q, tree, tok_beams(tree, 10**9))
    assert int(exact.min()) == 1000
    assert float((out - exact_attention(q, k, v, 8 ** -0.5)).abs().max()) < 1e-5


def test_tok_beams_share_the_upper_widths_with_auto_beams():
    for n, leaf, fan in [(1000, 16, 4), (4096, 64, 16)]:
        k, v = random_kv(1, n, 4, seed=n)
        tree = build_tree(k, v, leaf=leaf, fanout=fan)
        for frac in (0.02, 0.05, 0.3):
            assert auto_beams(tree, frac) == tok_beams(tree, frac * n)


def reference_masses(q: torch.Tensor, k: torch.Tensor, tree: GTree, rule, widths, scale: float) -> torch.Tensor:
    """Token masses [H, C, N] of a budget rule, from the definition (float64, one row at a time). rule: ("mass", P) or
    ("head", kk) with kk [H, C] long, the leaves each row reads. widths: the physical beams, top level first."""
    h, c, _ = q.shape
    n, f, depth = tree.n_tokens, tree.fanout, tree.depth
    tok0 = tree.levels[0].tok
    out = torch.zeros(h, c, n, dtype=torch.float64)
    for hh in range(h):
        leaf_tokens = {j: [int(t) for t in tok0[hh, j].tolist() if t >= 0] for j in range(tok0.shape[1])}
        for cc in range(c):
            qv = q[hh, cc].double()
            expanded = None
            summaries = []  # (level, node, logit) of the candidates that are not expanded
            for i in range(depth):
                lvl = depth - 1 - i
                lv = tree.levels[lvl]
                cands = list(range(lv.count.shape[1])) if expanded is None else \
                    [j * f + ff for j in expanded for ff in range(f)]
                valid = [x for x in cands if int(lv.count[hh, x]) > 0]
                logit = {x: scale * float(qv @ lv.mean_k[hh, x].double()) + math.log(int(lv.count[hh, x])) for x in valid}
                order = sorted(valid, key=lambda x: -logit[x])
                if rule[0] == "mass":
                    z = sum(math.exp(logit[x]) for x in valid)
                    keep, before = [], 0.0
                    for x in order[: widths[i]]:
                        if not keep or before < rule[1]:
                            keep.append(x)
                        before += math.exp(logit[x]) / z
                else:
                    kk = int(rule[1][hh, cc])
                    if i == depth - 1:
                        width = kk
                    else:
                        width = min(widths[i], max(gt_spec.BEAM_FLOOR, -(-kk // f ** (depth - 1 - i))))
                    keep = order[:width]
                summaries += [(lvl, x, logit[x]) for x in valid if x not in keep]
                expanded = keep
            exact_tok = [t for j in expanded for t in leaf_tokens[j]]
            ex_logit = {t: scale * float(qv @ k[hh, t].double()) for t in exact_tok}
            z = sum(math.exp(v) for v in ex_logit.values()) + sum(math.exp(s[2]) for s in summaries)
            for t in exact_tok:
                out[hh, cc, t] += math.exp(ex_logit[t]) / z
            for lvl, x, logit in summaries:
                members = [t for j, toks in leaf_tokens.items() if j // (f ** lvl) == x for t in toks]
                for t in members:
                    out[hh, cc, t] += math.exp(logit) / z / len(members)
    return out.float()


def test_log_budget_grows_with_the_log_of_the_context_and_resolves_as_tok():
    assert log_budget(4096, 256) == pytest.approx(256.0)  # N0 = 2048: log2(2) = 1
    assert log_budget(16384, 256) == pytest.approx(768.0)  # log2(8) = 3
    assert log_budget(1000, 256) == pytest.approx(256.0)  # below N0 the budget is B0
    assert log_budget(8192, 100, 1024) == pytest.approx(300.0)  # N0 = 1024: log2(8) = 3
    for n, leaf, fan in [(4096, 64, 16), (16384, 64, 16), (1000, 16, 4)]:
        k, v = random_kv(1, n, 4, seed=n)
        tree = build_tree(k, v, leaf=leaf, fanout=fan)
        assert parse_gtree("gtree:log:256").resolve(tree) == tok_beams(tree, log_budget(n, 256))


def test_mass_and_head_resolve_to_the_physical_widths_of_their_cap():
    k, v = random_kv(2, 4096, 8, seed=1)
    tree = build_tree(k, v, leaf=64, fanout=16)
    cap = parse_gtree("gtree:mass:0.9:512").resolve(tree)
    assert cap == tok_beams(tree, 512) and cap[-1] == 8
    head = parse_gtree("gtree:head:256:2048")  # default cap: 8 * B(4096) = 2048 tokens = 32 leaves
    assert head.head_cap(tree) == 2048 and head.resolve(tree) == tok_beams(tree, 2048)


# ------------------------------------------------------------------------------------------------------- the mass rule


def test_mass_rule_keeps_the_smallest_prefix_that_covers_the_mass():
    logits = torch.tensor([2.0, 1.0, 0.0, -3.0])  # sorted, softmax about .63, .23, .09, .01
    s_top = logits[None, None]
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)[None]
    valid = torch.ones_like(s_top, dtype=torch.bool)
    cum = torch.softmax(logits, 0).cumsum(0)
    for mass in (0.1, 0.5, 0.7, 0.9, 0.99):
        keep = mass_keep(s_top, lse, valid, mass)[0, 0]
        want = int((cum < mass).sum()) + 1  # the smallest prefix whose mass reaches the target
        assert int(keep.sum()) == min(want, 4), mass
        assert keep[: int(keep.sum())].all() and not keep[int(keep.sum()):].any()  # a prefix
    assert mass_keep(s_top, lse, valid, 1.0)[0, 0].all()
    one = mass_keep(s_top, lse, torch.tensor([[[True, False, False, False]]]), 0.9)
    assert one[0, 0].tolist() == [True, False, False, False]  # the first candidate is always kept


@pytest.mark.parametrize("h,n,d,leaf,fan,c", [(2, 300, 8, 8, 4, 4), (1, 200, 4, 16, 4, 3)])
def test_mass_rule_every_token_is_represented_exactly_once(h, n, d, leaf, fan, c):
    """Against the definition: the token masses of tree_attend under the mass rule equal the reference's, for several P
    (every token gets exactly one term: its exact weight or its summary's share), and each row's masses sum to one."""
    k, _ = random_kv(h, n, d, seed=n)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n + 1)) * 1.5
    tree = build_tree(k, torch.eye(n)[None].expand(h, n, n).contiguous(), leaf=leaf, fanout=fan)
    for mass in (0.2, 0.6, 0.9, 0.97):
        beams = parse_gtree(f"gtree:mass:{mass}:100000").resolve(tree)
        masses, _, _, _ = tree_attend(q, tree, beams, scale=d ** -0.5, budget=RowBudget(mass=mass))
        ref = reference_masses(q, k, tree, ("mass", mass), beams, d ** -0.5)
        assert float((masses - ref).abs().max()) < 1e-5, mass
        assert torch.allclose(masses.sum(-1), torch.ones(h, c), atol=1e-5)


def test_mass_one_with_the_whole_tree_is_exact_attention_and_small_mass_reads_less():
    h, n, d = 2, 1000, 8
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(h, 5, d, generator=torch.Generator().manual_seed(2))
    beams = parse_gtree("gtree:mass:1.0:100000").resolve(tree)
    out, _, exact, _ = tree_attend(q, tree, beams, budget=RowBudget(mass=1.0))
    assert torch.allclose(out, exact_attention(q, k, v, d ** -0.5), atol=1e-5)
    assert int(exact.min()) == n
    small, _, reads_small, _ = tree_attend(q, tree, beams, budget=RowBudget(mass=0.05))
    assert int(reads_small.max()) < n // 4


def test_mass_read_statistics_count_the_kept_leaves_and_respect_the_cap():
    """The exact tokens a row reads are those of the leaves tree_read keeps (not the cap), and the cap bounds them."""
    h, n, d = 2, 2000, 8
    k, v = random_kv(h, n, d, seed=8)
    tree = build_tree(k, v, leaf=32, fanout=8)
    q = torch.randn(h, 9, d, generator=torch.Generator().manual_seed(4)) * 2.0
    cap_tokens = 256
    beams = parse_gtree(f"gtree:mass:0.97:{cap_tokens}").resolve(tree)
    info = {}
    _, scored, exact, _ = tree_attend(q, tree, beams, budget=RowBudget(mass=0.97), info=info)
    kept, scored_r, exact_r = tree_read(q, tree, beams, budget=RowBudget(mass=0.97))
    assert torch.equal(exact, exact_r) and torch.equal(scored, scored_r)
    counts = tree.levels[0].count
    per_row = (kept.float() * counts[:, None, :].float()).sum(-1)
    assert torch.equal(per_row.long(), exact)
    assert torch.equal(info["k"], kept.sum(-1))
    assert int(exact.max()) <= cap_tokens + tree.leaf  # the leaves of the cap (a partial tail leaf is smaller)
    reads = token_reads(tree, kept)
    assert torch.equal(reads.sum(-1), exact)


# ------------------------------------------------------------------------------------------------------------ the head


def test_head_rows_are_the_log_budget_at_zero_and_clamped_on_a_log_scale():
    q = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(0))
    base = 200.0
    k0, b0 = head_rows(q, torch.zeros(2, 8), torch.zeros(2), base, 16)
    assert torch.allclose(b0, torch.full((2, 3), base)) and torch.allclose(k0, torch.full((2, 3), base / 16))
    w = torch.full((2, 8), 100.0)  # a huge log multiplier is clamped to the factor 8 (and -4 below)
    _, hi = head_rows(q, w, torch.zeros(2), base, 16)
    _, lo = head_rows(q, -w, torch.zeros(2), base, 16)
    assert float(hi.max()) == pytest.approx(8 * base, rel=1e-5) and float(lo.min()) == pytest.approx(base / 4, rel=1e-5)


def test_head_width_is_the_ceiling_of_the_leaves_over_the_span_with_the_floor_and_cap():
    k = torch.tensor([[1, 7, 16, 17]])
    assert head_width(k, 4, 1, 4, 100).tolist() == [[4, 4, 4, 5]]  # ceil(k / 4), at least 4
    assert head_width(k, 4, 2, 4, 100).tolist() == [[4, 4, 4, 4]]
    assert head_width(k, 4, 0, 1, 10).tolist() == [[1, 7, 10, 10]]  # the leaf count itself, capped at the width
    assert head_width(k, 4, 1, 4, 3).tolist() == [[3, 3, 3, 3]]


def test_head_zero_start_equals_the_log_budget_exactly_at_the_tree_level():
    """A zero head gives the log mode's output, scores, exact reads and kept leaves (gather, dense and sdpa)."""
    h, n, d, c = 2, 1000, 8, 6
    k, v = random_kv(h, n, d, seed=5)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(3))
    base = log_budget(n, 64, 64)
    beams_log = parse_gtree("gtree:log:64:64").resolve(tree)
    beams_head = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    k_real, budget = head_rows(q, torch.zeros(h, d), torch.zeros(h), base, tree.leaf)
    for impl in ("gather", "dense", "sdpa"):
        o_log, s_log, e_log, sets_log = tree_attend(q, tree, beams_log, impl=impl, keep_sets=True)
        o_head, s_head, e_head, sets_head = tree_attend(q, tree, beams_head, impl=impl, keep_sets=True,
                                                        budget=RowBudget(k_real=k_real, budget=budget))
        assert float((o_head - o_log).abs().max()) < 1e-6, impl
        assert torch.equal(s_head, s_log) and torch.equal(e_head, e_log), impl
        kept_log, _, _ = tree_read(q, tree, beams_log)
        kept_head, _, _ = tree_read(q, tree, beams_head, budget=RowBudget(k_real=k_real, budget=budget))
        assert torch.equal(kept_log, kept_head), impl


@pytest.mark.parametrize("h,n,d,leaf,fan,c", [(2, 300, 8, 8, 4, 4), (1, 200, 4, 16, 4, 3)])
def test_head_rule_every_token_is_represented_exactly_once_against_the_reference(h, n, d, leaf, fan, c):
    k, _ = random_kv(h, n, d, seed=n + 2)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n)) * 1.5
    tree = build_tree(k, torch.eye(n)[None].expand(h, n, n).contiguous(), leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:8:4:100000").resolve(tree)
    for kk in (1, 3, 7, 12):
        kr = torch.full((h, c), float(kk))
        masses, _, exact, _ = tree_attend(q, tree, beams, scale=d ** -0.5, budget=RowBudget(k_real=kr, budget=kr * leaf))
        ref = reference_masses(q, k, tree, ("head", torch.full((h, c), kk, dtype=torch.long)), beams, d ** -0.5)
        assert float((masses - ref).abs().max()) < 1e-5, kk


@pytest.mark.parametrize("rule", ["mass", "head"])
def test_gather_dense_and_sdpa_agree_for_the_dynamic_budgets_and_the_pointer_reads_match(rule):
    """Output, query gradient, read statistics and kept leaves of the three implementations agree under each rule, and the
    kept leaves tree_read reports (the pointer's read set) are the leaves the traversal expands."""
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=11)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(12))
    cot = torch.randn(h, c, d, generator=torch.Generator().manual_seed(13))
    if rule == "mass":
        beams = parse_gtree("gtree:mass:0.8:512").resolve(tree)
        budget = RowBudget(mass=0.8)
    else:
        beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
        kr = torch.randn(h, c, generator=torch.Generator().manual_seed(4)) * 1.5 + 5.0  # varied leaf counts per row
        budget = RowBudget(k_real=kr, budget=kr * leaf)
    runs = {}
    for impl in ("gather", "dense", "sdpa"):
        qq = q.clone().requires_grad_(True)
        info = {}
        out, sc, ex, sets = tree_attend(qq, tree, beams, impl=impl, keep_sets=True, budget=budget, info=info)
        (out * cot).sum().backward()
        kept, sc_r, ex_r = tree_read(q, tree, beams, budget=budget)
        expanded = torch.zeros_like(kept).scatter(-1, sets[-1], True)
        assert torch.equal(kept, expanded), impl  # the pointer reads what the traversal expands
        assert torch.equal(info["k"], kept.sum(-1)), impl
        assert torch.equal(sc_r, sc) and torch.equal(ex_r, ex), impl
        runs[impl] = (out.detach(), qq.grad, sc, ex)
    ref = runs["gather"]
    for impl in ("dense", "sdpa"):
        out, grad, sc, ex = runs[impl]
        assert float((out - ref[0]).abs().max()) < 1e-5, impl
        assert float((grad - ref[1]).abs().max()) < 1e-5, impl
        assert torch.equal(sc, ref[2]) and torch.equal(ex, ref[3]), impl


def test_soft_gate_is_the_hard_selection_as_the_temperature_goes_to_zero():
    """With a tiny temperature the soft leaves give the hard selection's output (dense and sdpa), for fractional leaf counts
    too: the threshold of k is the midpoint of the ranks k - 1 and k, interpolated for fractional k."""
    h, n, d, c = 2, 1000, 8, 6
    k, v = random_kv(h, n, d, seed=7)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(9))
    kr = torch.randn(h, c, generator=torch.Generator().manual_seed(2)) * 2 + 4.0
    budget_hard = RowBudget(k_real=kr, budget=kr * 16)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    hard, _, ex_hard, _ = tree_attend(q, tree, beams, impl="dense", budget=budget_hard)
    for impl in ("dense", "sdpa"):
        soft, _, ex_soft, _ = tree_attend(q, tree, beams, impl=impl, budget=RowBudget(k_real=kr, budget=kr * 16, temp=1e-6))
        assert float((soft - hard).abs().max()) < 1e-5, impl
        assert torch.equal(ex_soft, ex_hard), impl


def test_soft_gate_formulas_and_monotone_in_k():
    a = torch.tensor([[[5.0, 4.0, 3.0, 2.0, 1.0, 0.5]]])
    for k_int in (1, 2, 4):
        log_g, log_1mg, g = soft_leaf_gate(a, torch.tensor([[float(k_int)]]), temp=1e-3)
        expect = (torch.arange(6) < k_int).float()
        assert torch.allclose(g[0, 0], expect, atol=1e-6)
        assert torch.allclose(log_g.exp() + log_1mg.exp(), torch.ones(1, 1, 6), atol=1e-5)
    coarse = [float(soft_leaf_gate(a, torch.tensor([[kk]]), temp=1.0)[2].sum()) for kk in (1.0, 2.0, 2.5, 3.0, 4.0)]
    assert all(x < y for x, y in zip(coarse, coarse[1:]))  # the expected count grows with k


def test_soft_gate_gradient_reaches_the_leaf_count_at_every_k_including_a_full_pool():
    """The threshold moves with k even when the pool ends at the rank k (the virtual logit past the pool): the gradient
    of the expected reads with respect to k is non-zero at the pool's boundary too."""
    a = torch.tensor([[[3.0, 2.5, 2.0, 1.0]]], requires_grad=True)
    for kk in (2.0, 3.5, 4.0):
        k = torch.tensor([[kk]], requires_grad=True)
        g = soft_leaf_gate(a, k, temp=1.0)[2]
        g.sum().backward()
        assert float(k.grad.abs()) > 0, kk


def test_soft_threshold_gradients_reach_the_head_and_the_queries_in_both_forms():
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    base = log_budget(n, 64, 64)
    grads = {}
    for impl in ("dense", "sdpa"):
        q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(1), requires_grad=True)
        w = torch.zeros(h, d, requires_grad=True)
        b = torch.zeros(h, requires_grad=True)
        kr, bud = head_rows(q, w, b, base, leaf)
        info = {}
        out, _, _, _ = tree_attend(q, tree, beams, impl=impl, budget=RowBudget(k_real=kr, budget=bud, temp=1.0), info=info)
        loss = out.square().sum() + 0.1 * torch.log1p(info["expected"] / base).mean()
        loss.backward()
        assert all(bool(torch.isfinite(t).all()) for t in (q.grad, w.grad, b.grad))
        assert float(q.grad.abs().sum()) > 0 and float(w.grad.abs().sum()) > 0 and float(b.grad.abs().sum()) > 0
        grads[impl] = (q.grad.clone(), w.grad.clone(), b.grad.clone())
    for a, b_ in zip(grads["dense"], grads["sdpa"]):
        assert torch.allclose(a, b_, atol=1e-5, rtol=1e-4)


def test_soft_leaves_need_dense_or_sdpa():
    k, v = random_kv(1, 200, 4, seed=1)
    tree = build_tree(k, v, leaf=16, fanout=4)
    beams = parse_gtree("gtree:head:16:16:4000").resolve(tree)
    q = torch.randn(1, 3, 4)
    kr = torch.full((1, 3), 2.0)
    with pytest.raises(ValueError, match="dense or sdpa"):
        tree_attend(q, tree, beams, impl="gather", budget=RowBudget(k_real=kr, budget=kr, temp=1.0))


def test_requested_penalty_lowers_the_leaves_on_a_toy_problem():
    """Descending the read penalty alone (on the requested tokens) moves the head to read fewer leaves: the mean k falls."""
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    base = log_budget(n, 64, 64)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(2))
    w = torch.zeros(h, d, requires_grad=True)
    b = torch.zeros(h, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=0.05)
    means = []
    for _ in range(40):
        kr, bud = head_rows(q, w, b, base, leaf)
        info = {}
        tree_attend(q, tree, beams, budget=RowBudget(k_real=kr, budget=bud, temp=1.0,
                                                     pen_k=head_penalty_leaves(q, w, b, base, leaf)), info=info)
        pen = torch.log1p(info["tokens"] / base).mean()
        opt.zero_grad()
        pen.backward()
        opt.step()
        means.append(float(info["k"].float().mean()))
    assert means[-1] < 0.5 * means[0], means[::10]


@pytest.mark.parametrize("temp", [None, 1.0, 0.05])
def test_requested_penalty_at_a_zero_head_is_the_hard_read_over_the_budget(temp):
    """At a zero head the requested tokens are B(N), and the hard read is leaf * k: for a B(N) that is a whole number of
    leaves they are the same, so the read over budget is exactly one, whatever the temperature (the soft gates move the
    task's gradient, never the read that the penalty and the dual update price)."""
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=5)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    base = 3.0 * leaf  # three whole leaves
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(6))
    w, b = torch.zeros(h, d), torch.zeros(h)
    kr, bud = head_rows(q, w, b, base, leaf)
    info = {}
    tree_attend(q, tree, beams, impl="dense", budget=RowBudget(k_real=kr, budget=bud, temp=temp,
                                                              pen_k=head_penalty_leaves(q, w, b, base, leaf)), info=info)
    assert torch.equal(info["k"], torch.full((h, c), 3, dtype=torch.long))
    hard_over_budget = info["k"].float() * leaf / base
    assert torch.equal(info["tokens"] / base, hard_over_budget)
    assert torch.equal(hard_over_budget, torch.ones(h, c))


def test_penalty_gradient_points_to_smaller_budgets_and_the_clamps_are_one_sided():
    """The penalty's gradient with respect to the head's bias is positive (a smaller budget lowers the penalty) inside the
    range and past its top (the straight-through clamp of clamp_up_ste brings the row back); below the bottom of the range
    the budget cannot go lower, so the penalty has no gradient there. The budget itself (the task path) is flat past the top."""
    h, c, d, leaf, base = 2, 5, 8, 16, 48.0
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(7))

    def penalty_grad(bias: float):
        w = torch.zeros(h, d, requires_grad=True)
        b = torch.full((h,), bias, requires_grad=True)
        torch.log1p(head_penalty_leaves(q, w, b, base, leaf) * leaf / base).mean().backward()
        return b.grad.clone(), w.grad.clone()

    gb, gw = penalty_grad(0.0)
    assert bool((gb > 0).all()) and float(gw.abs().sum()) > 0
    gb_top, _ = penalty_grad(10.0)
    assert bool((gb_top > 0).all())
    gb_low, _ = penalty_grad(-10.0)
    assert float(gb_low.abs().sum()) == 0.0
    b_top = torch.full((h,), 10.0, requires_grad=True)
    _, budget_top = head_rows(q, torch.zeros(h, d), b_top, base, leaf)
    budget_top.sum().backward()
    assert float(b_top.grad.abs().sum()) == 0.0  # the task path (the budget) is clamped flat past the top
    x = torch.tensor([-1.0, 0.5, 3.0], requires_grad=True)
    y = clamp_up_ste(x, 1.0)
    assert y.tolist() == [-1.0, 0.5, 1.0]
    y.sum().backward()
    assert x.grad.tolist() == [1.0, 1.0, 1.0]


def test_the_task_gradient_reaches_the_head_through_the_soft_threshold_alone():
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    base = log_budget(n, 64, 64)
    for impl in ("dense", "sdpa"):
        q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(1))
        w = torch.zeros(h, d, requires_grad=True)
        b = torch.zeros(h, requires_grad=True)
        kr, bud = head_rows(q, w, b, base, leaf)
        out, _, _, _ = tree_attend(q, tree, beams, impl=impl, budget=RowBudget(k_real=kr, budget=bud, temp=1.0))
        out.square().sum().backward()  # the task loss alone: no penalty
        assert float(w.grad.abs().sum()) > 0 and float(b.grad.abs().sum()) > 0, impl


def test_toy_training_with_the_requested_penalty_reduces_the_read_gradually_and_the_task_holds_it():
    """A toy run of the head (Adam, the soft gates in the dense form). The target is the exact attention over the whole
    context, which gains from the leaves a row reads: one leaf is about 1.7 times the error of four, so the task pulls the
    read up. With lambda 0.1 the penalty pulls the mean leaves down gradually (no step cuts the read by more than half, and
    it never reaches the one-leaf minimum); with lambda 0.001 the task wins and the read rises."""
    h, n, d, leaf, fan, c = 2, 1000, 8, 16, 4, 6
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    beams = parse_gtree("gtree:head:64:64:4000").resolve(tree)
    base = log_budget(n, 64, 64)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(2))
    target = exact_attention(q, k, v, d ** -0.5)

    def run(lam: float, steps: int) -> list[float]:
        w = torch.zeros(h, d, requires_grad=True)
        b = torch.zeros(h, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        means = []
        for _ in range(steps):
            kr, bud = head_rows(q, w, b, base, leaf)
            info = {}
            out, _, _, _ = tree_attend(q, tree, beams, impl="dense", info=info,
                                       budget=RowBudget(k_real=kr, budget=bud, temp=1.0,
                                                        pen_k=head_penalty_leaves(q, w, b, base, leaf)))
            task = (out - target).square().sum(-1).mean()
            pen = torch.log1p(info["tokens"] / base).mean()
            opt.zero_grad()
            (task + lam * pen).backward()
            opt.step()
            means.append(float(info["k"].float().mean()))
        return means

    down = run(0.1, 8)
    assert down[-1] < down[0] and min(down) >= 2.0, down
    assert all(after >= 0.5 * before for before, after in zip(down, down[1:])), down
    up = run(0.001, 8)
    assert up[-1] > up[0], up


def test_read_penalty_formulas_and_the_log_mode_is_the_one_sided_penalty():
    r = torch.tensor([0.5, 1.0, 2.0])
    assert torch.equal(read_penalty(r, "log"), torch.log1p(r).mean())
    row = read_penalty(r, "target", target=0.75, target_mode="row")
    assert float(row) == pytest.approx(float(((r.log() - math.log(0.75)) ** 2).mean()))
    mean = read_penalty(r, "target", target=0.75, target_mode="mean")
    assert float(mean) == pytest.approx((math.log(float(r.mean())) - math.log(0.75)) ** 2)
    with pytest.raises(ValueError):
        read_penalty(r, "linear")
    with pytest.raises(ValueError):
        read_penalty(r, "target", target=0.0)
    with pytest.raises(ValueError):
        read_penalty(r, "target", target_mode="both")


@pytest.mark.parametrize("target_mode", ["row", "mean"])
def test_target_penalty_pushes_the_read_to_the_target_from_both_sides(target_mode):
    """The gradient of the target penalty (target 0.75) in the head's bias. At a zero head the read is B and the gradient is
    positive, so a descent step lowers the budget; at a read of 0.3 B it is negative, so the budget rises; at the target it
    vanishes; past the top of the head's range the straight-through clamp still pushes it down. The one-sided log penalty
    pushes down at both 1.0 B and 0.3 B."""
    h, c, d, leaf, base = 2, 5, 8, 16, 160.0
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(7))

    def grad_bias(bias: float, mode: str = "target") -> torch.Tensor:
        w = torch.zeros(h, d)
        b = torch.full((h,), bias, requires_grad=True)
        requested = head_penalty_leaves(q, w, b, base, leaf) * leaf / base
        read_penalty(requested.reshape(-1), mode, 0.75, target_mode).backward()
        return b.grad

    assert bool((grad_bias(0.0) > 0).all())  # the zero head, read = B: pushed down toward 0.75
    assert bool((grad_bias(math.log(0.3)) < 0).all())  # read = 0.3 B: pushed up toward 0.75
    assert float(grad_bias(math.log(0.75)).abs().max()) < 1e-6  # at the target: no pull
    assert bool((grad_bias(10.0) > 0).all())  # above the head's range: the clamp is straight-through, pushed down
    assert bool((grad_bias(0.0, "log") > 0).all()) and bool((grad_bias(math.log(0.3), "log") > 0).all())


def test_target_mean_mode_lets_the_rows_spread_while_the_mean_read_holds_the_target():
    """A toy head (Adam, 400 steps). Half the rows (group A) need a read of B, the other half (group B) half of B: a synthetic
    task loss mean_i (log(R_i / B) - need_i)^2 pulls each row to its need, and the target penalty (target 0.75, lambda 1)
    prices the read. The arithmetic mean of the needs is 0.75: mode mean keeps both groups at their needs (the rows spread,
    std of log R about log 2 / 2), while mode row pulls every row toward 0.75, so the rows bunch up near it."""
    h, c, d, leaf, base = 1, 16, 4, 16, 160.0
    gen = torch.Generator().manual_seed(11)
    group = torch.zeros(h, c, d)
    group[0, :8, 0] = 1.0
    group[0, 8:, 0] = -1.0
    q = group + 0.05 * torch.randn(h, c, d, generator=gen)
    need = torch.tensor([0.0] * 8 + [math.log(0.5)] * 8)

    def run(target_mode: str) -> tuple[float, float]:
        w = torch.zeros(h, d, requires_grad=True)
        b = torch.zeros(h, requires_grad=True)
        opt = torch.optim.Adam([w, b], lr=0.05)
        for _ in range(400):
            requested = (head_penalty_leaves(q, w, b, base, leaf) * leaf / base).reshape(-1)
            task = (torch.log(requested) - need).square().mean()
            loss = task + read_penalty(requested, "target", 0.75, target_mode)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            requested = (head_penalty_leaves(q, w, b, base, leaf) * leaf / base).reshape(-1)
        return float(requested.mean()), float(torch.log(requested).std(unbiased=False))

    mean_m, spread_m = run("mean")
    mean_r, spread_r = run("row")
    assert abs(mean_m / 0.75 - 1) < 0.05 and abs(mean_r / 0.75 - 1) < 0.05, (mean_m, mean_r)
    assert spread_m > 0.3 and spread_r < 0.22 and spread_m > spread_r + 0.1, (spread_m, spread_r)


def test_head_penalty_leaves_ste_low_recovers_collapsed_budget_under_target_penalty():
    """With ste_low=True, bias below HEAD_GAIN[0] still gets upward gradient under target=0.8 (b.grad < 0 pulls up)."""
    h, c, d, leaf, base = 2, 5, 8, 16, 128.0
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(11))
    w = torch.zeros(h, d, requires_grad=True)
    b = torch.full((h,), -10.0, requires_grad=True)
    req_off = head_penalty_leaves(q, w, b, base, leaf, ste_low=False) * leaf / base
    read_penalty(req_off, "target", 0.8, "mean").backward()
    assert float(b.grad.abs().sum()) == 0.0

    w.grad = None
    b.grad = None
    req_on = head_penalty_leaves(q, w, b, base, leaf, ste_low=True) * leaf / base
    read_penalty(req_on, "target", 0.8, "mean").backward()
    assert bool((b.grad < 0).all())
    assert float(clamp_down_ste(torch.tensor([-3.0, 0.5]), -1.0)[0]) == -1.0
