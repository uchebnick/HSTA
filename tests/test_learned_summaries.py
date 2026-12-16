"""Tests of the learned summaries (Fix E; gtree.mix and GTreeOpts.summary_mix): the
sub-summaries against their definitions, their mass and counts, the identity at zero probes (every implementation, with and
without the Jensen term, fixed and head budgets, the minimum level), the three implementations on random probes (outputs and
gradients to q, probes and bias), full beams and the read sets, the gradient of mix_summaries (double precision), the leaf
layout, the diagnostics and the refusals. CPU, fast; tiny trees and random data."""

from __future__ import annotations

import pytest
import torch

from gtree import GTreeOpts, SummaryMix, auto_beams, build_tree, mix_summaries, parse_gtree, to_leaf_layout, tree_attend, tree_read
from gtree.attend import _beam, _per_node
from gtree.budget import RowBudget, head_rows, log_budget
from gtree.mix import term_flags

IMPLS = ("gather", "dense", "sdpa")


def random_kv(h: int, n: int, d: int, dv: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g) * torch.linspace(0.5, 1.5, d)  # anisotropic: the variances differ per dimension
    v = torch.randn(h, n, dv, generator=g)
    return k, v


def tree_for(seed: int = 0, h: int = 2, n: int = 300, d: int = 6, dv: int = 4, leaf: int = 8, fanout: int = 2, var: bool = True):
    k, v = random_kv(h, n, d, dv, seed)
    return build_tree(k, v, leaf=leaf, fanout=fanout, var=var), k, v


def random_probes(tree, m: int, seed: int = 1, scale: float = 0.5):
    g = torch.Generator().manual_seed(seed)
    d = tree.keys.shape[-1]
    return (torch.randn(tree.n_kv, m, d, generator=g) * scale, torch.randn(tree.n_kv, m, generator=g) * 0.3)


def node_members(tree, level: int, head: int, node: int) -> torch.Tensor:
    """The token ids under node `node` of `level` (bottom-up index) of one KV head, from the leaf slots."""
    f = tree.fanout
    tok = tree.levels[0].tok[head, node * f ** level: (node + 1) * f ** level].reshape(-1)
    return tok[tok >= 0]


def top_first_offset(tree, level: int) -> int:
    """The index of the first node of `level` in the top-first node order of the mix (the levels above come first)."""
    return sum(int(tree.levels[j].count.shape[1]) for j in range(level + 1, tree.depth))


def node_counts_top_first(tree) -> torch.Tensor:
    return torch.cat([lv.count for lv in reversed(tree.levels)], dim=1).float()  # [H, M]


def queries(tree, c: int = 9, seed: int = 2) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randn(tree.n_kv, c, tree.keys.shape[-1], generator=g)


def head_budget(tree, q: torch.Tensor, spec: str, temp):
    """(beams, budget) of a gtree:head mode with a small random learned budget (so that the rows differ)."""
    g = torch.Generator().manual_seed(4)
    w = torch.randn(tree.n_kv, q.shape[-1], generator=g) * 0.2
    b = torch.randn(tree.n_kv, generator=g) * 0.2
    parsed = parse_gtree(spec)
    base = log_budget(tree.n_tokens, *parsed.head)
    k_real, budget = head_rows(q, w, b, base, tree.leaf)
    return parsed.resolve(tree), RowBudget(k_real=k_real, budget=budget, temp=temp)


def exact_attention(q, k, v, scale):
    s = torch.einsum("hcd,hnd->hcn", q, k) * scale
    return torch.einsum("hcn,hnd->hcd", torch.softmax(s, dim=-1), v)


# ------------------------------------------------------------------------------------- the sub-summaries against definitions


@pytest.mark.parametrize("m", [2, 3])
def test_the_sub_summaries_are_the_softmax_weighted_means_of_their_members(m):
    tree, k, v = tree_for(seed=3, h=2, n=200, d=5, dv=3, leaf=8, fanout=2)
    probes, bias = random_probes(tree, m, seed=5)
    mix = mix_summaries(tree, probes, bias, min_level=0, var=True)
    checked = 0
    for level in range(tree.depth):
        for head in range(tree.n_kv):
            for node in range(tree.levels[level].count.shape[1]):
                members = node_members(tree, level, head, node)
                if members.numel() == 0:
                    continue
                kk, vv = k[head, members], v[head, members]
                mu = kk.mean(0)
                logits = (kk - mu) @ probes[head].T + bias[head]  # [n, m]
                a = torch.softmax(logits, dim=-1)
                n = a.sum(0)
                kt = (a.T @ kk) / n[:, None]
                vt = (a.T @ vv) / n[:, None]
                var = torch.stack([(a[:, j:j + 1] * (kk - kt[j]).square()).sum(0) / n[j] for j in range(m)])
                t0 = (top_first_offset(tree, level) + node) * m
                for j in range(m):
                    t = t0 + j
                    assert torch.allclose(mix.kt[head, t], kt[j], atol=1e-5), (level, node, j)
                    assert torch.allclose(mix.vt[head, t], vt[j], atol=1e-5), (level, node, j)
                    assert torch.allclose(mix.logn[head, t].exp(), n[j], rtol=1e-4, atol=1e-6), (level, node, j)
                    assert torch.allclose(mix.var[head, t], var[j], atol=1e-5), (level, node, j)
                    assert float(mix.rad[head, t]) == pytest.approx(float(tree.levels[level].radius[head, node]))
                checked += 1
    assert checked > 0


def test_the_sub_summaries_preserve_the_mass_of_every_node_and_every_token_is_counted_once():
    tree, _, _ = tree_for(seed=4)
    probes, bias = random_probes(tree, 4, seed=6)
    mix = mix_summaries(tree, probes, bias, min_level=0, var=True)
    counts = node_counts_top_first(tree)  # [H, M]
    sums = mix.logn.exp().reshape(tree.n_kv, -1, mix.m).sum(-1)  # sum_j n_Aj per node
    assert torch.allclose(sums, counts, rtol=1e-4, atol=1e-5)
    # per level: every token is in exactly one sub-summary of each level (the mass of the level is the token count)
    top_first = list(reversed(tree.levels))
    off = 0
    for lv in top_first:
        block = mix.logn[:, off: off + lv.count.shape[1] * mix.m].exp().sum(-1)
        assert torch.allclose(block, torch.full_like(block, float(tree.n_tokens)), rtol=1e-4)
        off += lv.count.shape[1] * mix.m
    # every token once in a row's read: exact tokens read + the counts of the summary nodes = N
    q = queries(tree)
    for mode in ("gtree:tok:24", "gtree:auto:0.3"):
        beams = parse_gtree(mode).resolve(tree)
        opts = GTreeOpts(summary_mix=4, summary_mix_min_level=0)
        out, _, exact, _ = tree_attend(q, tree, beams, impl="gather", opts=opts, mix=mix)
        beam = _beam(q, tree, beams, q.shape[-1] ** -0.5, False, opts=opts)
        summary = _per_node(tree, beam, beam.summary, False)
        total = exact.float() + (summary.float() * counts[:, None, :]).sum(-1)
        assert torch.equal(total.long(), torch.full_like(exact, tree.n_tokens)), mode


def test_levels_below_the_minimum_level_keep_the_node_means_exactly():
    tree, _, _ = tree_for(seed=5)
    probes, bias = random_probes(tree, 4, seed=7)
    mix = mix_summaries(tree, probes, bias, min_level=1, var=True)
    m = mix.m
    live = mix.live.reshape(-1, m)
    top = int(sum(int(lv.count.shape[1]) for lv in tree.levels[1:]))
    assert not bool(live[top:, 1:].any()) and bool(live[top:, 0].all()) and bool(live[:top].all())
    for node in range(tree.levels[0].count.shape[1]):
        for head in range(tree.n_kv):
            c = int(tree.levels[0].count[head, node])
            if c == 0:
                continue
            t = (top_first_offset(tree, 0) + node) * m
            assert torch.allclose(mix.kt[head, t], tree.levels[0].mean_k[head, node], atol=1e-5)
            assert torch.allclose(mix.vt[head, t], tree.levels[0].mean_v[head, node], atol=1e-5)
            assert torch.allclose(mix.logn[head, t].exp(), torch.tensor(float(c)), rtol=1e-5)


def test_zero_probes_split_every_node_evenly_and_the_diagnostics_say_so():
    tree, _, _ = tree_for(seed=6)
    m = 4
    mix = mix_summaries(tree, torch.zeros(tree.n_kv, m, tree.keys.shape[-1]), torch.zeros(tree.n_kv, m), var=True)
    assert mix.normalised_entropy() == pytest.approx(1.0, abs=1e-5)
    assert mix.sub_share() == pytest.approx([0.25] * 4, abs=1e-6)
    rnd = mix_summaries(tree, *random_probes(tree, m, seed=8, scale=2.0))
    assert 0.0 < rnd.normalised_entropy() < 1.0
    assert rnd.tokens == tree.n_tokens * tree.depth and rnd.entropy.shape == (tree.n_kv,)


# --------------------------------------------------------------------------------------------- the identity at zero probes


@pytest.mark.parametrize("jensen", [False, True])
@pytest.mark.parametrize("min_level", [0, 1])
@pytest.mark.parametrize("budget_kind", ["fixed", "head_hard", "head_soft"])
def test_zero_probes_give_the_node_mean_output_exactly_for_every_implementation(jensen, min_level, budget_kind):
    """With p = 0 and c = 0 every sub-summary is the node mean with count n / m, so the softmax is today's: the outputs, the
    scores, the read counts agree to float tolerance, for every implementation (the soft gates: dense and sdpa)."""
    tree, _, _ = tree_for(seed=7, h=2, n=400, d=6, dv=4, leaf=8, fanout=2)
    q = queries(tree, c=11)
    if budget_kind == "fixed":
        beams, budget, temp = auto_beams(tree, 0.2), None, None
    else:
        beams, budget = head_budget(tree, q, "gtree:head:24", temp=1.0 if budget_kind == "head_soft" else None)
    base_opts = GTreeOpts(jensen_logits=jensen, jensen_select=jensen) if jensen else None
    for m in (2, 4):
        opts = GTreeOpts(jensen_logits=jensen, jensen_select=jensen, summary_mix=m, summary_mix_min_level=min_level)
        mix = mix_summaries(tree, torch.zeros(tree.n_kv, m, q.shape[-1]), torch.zeros(tree.n_kv, m), min_level=min_level,
                            var=jensen)
        for impl in IMPLS:
            if budget_kind == "head_soft" and impl == "gather":
                continue  # the soft gates run in dense and sdpa only
            ref = tree_attend(q, tree, beams, impl=impl, opts=base_opts, budget=budget)
            got = tree_attend(q, tree, beams, impl=impl, opts=opts, mix=mix, budget=budget)
            assert float((got[0] - ref[0]).abs().max()) < 1e-5, (m, impl)
            assert torch.equal(got[1], ref[1]) and torch.equal(got[2], ref[2]), (m, impl)


def test_full_beams_are_exact_attention_whatever_the_probes():
    """Every node kept: no summary term is left, so the probes do not enter, and the output is exact attention."""
    tree, k, v = tree_for(seed=8, h=2, n=180, d=6, dv=4, leaf=8, fanout=2)
    q = queries(tree, c=7)
    full = tree.full_beams()
    for seed in (9, 10):
        mix = mix_summaries(tree, *random_probes(tree, 3, seed=seed), var=True)
        opts = GTreeOpts(jensen_logits=True, jensen_select=True, summary_mix=3, summary_mix_min_level=0)
        for impl in IMPLS:
            out = tree_attend(q, tree, full, impl=impl, opts=opts, mix=mix)[0]
            exact = exact_attention(q, k, v, q.shape[-1] ** -0.5)
            assert float((out - exact).abs().max()) < 1e-5, (seed, impl)


# -------------------------------------------------------------------------------------- the three implementations on random probes


@pytest.mark.parametrize("jensen", [False, True])
@pytest.mark.parametrize("min_level", [0, 1])
@pytest.mark.parametrize("budget_kind", ["fixed", "head_hard", "head_soft"])
def test_the_implementations_agree_on_outputs_and_on_the_gradients_to_q_probes_and_bias(jensen, min_level, budget_kind):
    tree, _, _ = tree_for(seed=11, h=2, n=320, d=6, dv=4, leaf=8, fanout=2)
    q0 = queries(tree, c=10)
    if budget_kind == "fixed":
        beams, budget = auto_beams(tree, 0.2), None
    else:
        beams, budget = head_budget(tree, q0, "gtree:head:24", temp=1.0 if budget_kind == "head_soft" else None)
    m = 3
    probes0, bias0 = random_probes(tree, m, seed=12, scale=0.8)
    opts = GTreeOpts(jensen_logits=jensen, jensen_select=jensen, summary_mix=m, summary_mix_min_level=min_level)
    results = {}
    for impl in IMPLS:
        if budget_kind == "head_soft" and impl == "gather":
            continue
        q = q0.clone().requires_grad_()
        p = probes0.clone().requires_grad_()
        c = bias0.clone().requires_grad_()
        mix = mix_summaries(tree, p, c, min_level=min_level, var=jensen)
        out = tree_attend(q, tree, beams, impl=impl, opts=opts, mix=mix, budget=budget)[0]
        loss = (out * torch.linspace(-1, 1, out.numel()).reshape(out.shape)).sum()
        results[impl] = (out.detach(), *torch.autograd.grad(loss, [q, p, c]))
    ref = results["sdpa"] if "gather" not in results else results["gather"]
    for impl, got in results.items():
        for name, a, b in zip(("out", "grad_q", "grad_probes", "grad_bias"), got, ref):
            assert float((a - b).abs().max()) < 1e-5 * max(1.0, float(b.abs().max())), (impl, name)
    assert float(results["sdpa"][2].norm()) > 0 and float(results["sdpa"][3].norm()) > 0


# ---------------------------------------------------------------------------------------------------------- reads and gradients


def test_the_read_set_does_not_depend_on_the_probes():
    """The selection keeps scoring the node means, so tree_read and the exact reads are the same for any probes."""
    tree, _, _ = tree_for(seed=13)
    q = queries(tree)
    beams = auto_beams(tree, 0.2)
    opts = GTreeOpts(summary_mix=4, summary_mix_min_level=0)
    kept_a, _, exact_a = tree_read(q, tree, beams, opts=opts)
    kept_b, _, exact_b = tree_read(q, tree, beams, opts=None)
    assert torch.equal(kept_a, kept_b) and torch.equal(exact_a, exact_b)
    for seed in (14, 15):
        mix = mix_summaries(tree, *random_probes(tree, 4, seed=seed, scale=3.0), min_level=0)
        out, _, exact, _ = tree_attend(q, tree, beams, impl="gather", opts=opts, mix=mix)
        assert torch.equal(exact, exact_a)


def test_gradcheck_of_mix_summaries_in_double_precision():
    tree, _, _ = tree_for(seed=16, h=1, n=40, d=3, dv=2, leaf=4, fanout=2)
    m = 3
    g = torch.Generator().manual_seed(17)
    p = (torch.randn(1, m, 3, generator=g, dtype=torch.float64) * 0.5).requires_grad_()
    c = (torch.randn(1, m, generator=g, dtype=torch.float64) * 0.3).requires_grad_()

    def f(pp, cc):
        mx = mix_summaries(tree, pp, cc, min_level=0, var=True)
        wk = torch.linspace(-1, 1, mx.kt.numel(), dtype=torch.float64).reshape(mx.kt.shape)
        wv = torch.linspace(1, -1, mx.vt.numel(), dtype=torch.float64).reshape(mx.vt.shape)
        wn = torch.cos(torch.arange(mx.logn.numel(), dtype=torch.float64)).reshape(mx.logn.shape)
        wr = torch.sin(torch.arange(mx.var.numel(), dtype=torch.float64)).reshape(mx.var.shape)
        return (mx.kt * wk).sum() + (mx.vt * wv).sum() + (mx.logn * wn).sum() + (mx.var * wr).sum()

    assert torch.autograd.gradcheck(f, (p, c), eps=1e-6, atol=1e-6, rtol=1e-4)


def test_the_gradient_to_the_probes_is_zero_at_zero_start_and_small_otherwise():
    """The reason the decider starts the probes at a small random value: with p = c = 0 the sub-summaries of a node are
    identical, so every sub-summary gets the same gradient and the softmax over them passes none to the probes. At 1e-3 the
    probes get a gradient linear in the scale, and the output moves by second order only."""
    tree, _, _ = tree_for(seed=18)
    q = queries(tree)
    beams = auto_beams(tree, 0.2)
    target = torch.randn(tree.n_kv, q.shape[1], tree.values.shape[-1], generator=torch.Generator().manual_seed(19))
    base = tree_attend(q, tree, beams, impl="gather")[0]
    norms = {}
    for scale in (0.0, 1e-3, 1e-2):
        p = (torch.randn(tree.n_kv, 4, tree.keys.shape[-1], generator=torch.Generator().manual_seed(20)) * scale).requires_grad_()
        c = torch.zeros(tree.n_kv, 4, requires_grad=True)
        opts = GTreeOpts(summary_mix=4, summary_mix_min_level=0)
        out = tree_attend(q, tree, beams, impl="gather", opts=opts, mix=mix_summaries(tree, p, c, min_level=0))[0]
        gp, = torch.autograd.grad(((out - target) ** 2).sum(), [p])
        norms[scale] = float(gp.norm())
        if scale == 0.0:
            assert norms[scale] == 0.0
        if scale == 1e-3:
            assert float((out.detach() - base).abs().max()) < 1e-5  # second order in the scale
    assert norms[1e-3] > 0 and norms[1e-2] > 5 * norms[1e-3]


# ------------------------------------------------------------------------------------------------------------ layout and refusals


def test_the_leaf_layout_tree_gives_the_same_sub_summaries():
    tree, _, _ = tree_for(seed=21)
    probes, bias = random_probes(tree, 4, seed=22)
    lt = to_leaf_layout(tree)
    a = mix_summaries(tree, probes, bias, min_level=0, var=True)
    b = mix_summaries(lt, probes, bias, min_level=0, var=True)
    for name in ("kt", "vt", "logn", "var"):
        assert torch.allclose(getattr(a, name), getattr(b, name), atol=1e-5), name
    q = queries(tree)
    beams = auto_beams(tree, 0.2)
    opts = GTreeOpts(jensen_logits=True, summary_mix=4, summary_mix_min_level=0)
    oa = tree_attend(q, tree, beams, impl="sdpa", opts=opts, mix=a)[0]
    ob = tree_attend(q, lt, beams, impl="sdpa", opts=opts, mix=b)[0]
    assert float((oa - ob).abs().max()) < 1e-5


def test_the_mix_and_the_options_are_checked():
    tree, _, _ = tree_for(seed=23)
    q = queries(tree)
    beams = auto_beams(tree, 0.2)
    probes, bias = random_probes(tree, 3, seed=24)
    mix = mix_summaries(tree, probes, bias, min_level=0, var=False)
    opts = GTreeOpts(summary_mix=3, summary_mix_min_level=0)
    with pytest.raises(ValueError, match="needs opts.summary_mix"):
        tree_attend(q, tree, beams, opts=None, mix=mix)
    with pytest.raises(ValueError, match="needs the sub-summaries"):
        tree_attend(q, tree, beams, opts=opts)
    with pytest.raises(ValueError, match="m=3"):
        tree_attend(q, tree, beams, opts=GTreeOpts(summary_mix=4), mix=mix)
    with pytest.raises(ValueError, match="min_level"):
        tree_attend(q, tree, beams, opts=GTreeOpts(summary_mix=3, summary_mix_min_level=1), mix=mix)
    with pytest.raises(ValueError, match="var=True"):
        tree_attend(q, tree, beams, opts=GTreeOpts(jensen_logits=True, summary_mix=3), mix=mix)
    other, _, _ = tree_for(seed=25, h=1)  # one KV head: the mix of two heads does not fit it
    with pytest.raises(ValueError, match="another tree"):
        tree_attend(q[:1], other, auto_beams(other, 0.2), opts=opts, mix=mix)
    with pytest.raises(ValueError, match="do not combine"):
        GTreeOpts(summary_mix=3, vcorr_rank=4)
    with pytest.raises(ValueError, match="at least 2"):
        GTreeOpts(summary_mix=1)
    with pytest.raises(ValueError, match="probes"):
        mix_summaries(tree, probes[:1], bias, min_level=0)
    with pytest.raises(ValueError, match="at least 1"):
        mix_summaries(tree, torch.zeros(tree.n_kv, 0, probes.shape[-1]), torch.zeros(tree.n_kv, 0), min_level=0)
    assert not GTreeOpts().active and GTreeOpts(summary_mix=2).active
    assert isinstance(mix, SummaryMix) and mix.nodes == sum(int(lv.count.shape[1]) for lv in tree.levels)


def test_the_term_flags_are_node_major():
    flags = torch.tensor([[[True, False, True]]])  # [H=1, C=1, M=3]
    assert term_flags(flags, 2).tolist() == [[[True, True, False, False, True, True]]]
