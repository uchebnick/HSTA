"""Tests of impl "pages" (gtree.attend, _pages_chunk and _pages_core): the leaves a row reads as whole pages, with one softmax over
those pages and the summary terms. Against dense and sdpa (gather too, where it runs the case), pages gives the same output, the
same read counts and the same gradients to the queries, to the head's k_real and to the learned summaries' probes, for fixed beams,
the read modes (auto, tok, log, mass, the head budget hard and soft), both layouts, chunked and unchunked, with the summary
corrections (Fix A, Fix B), the learned summaries and fp16 keys. Also: full beams are exact attention; a row reads only the pages it
keeps (the other keys and values can be anything finite); the default chunk is bounded by PAGES_BYTES; pages is opt-in.
CPU, fast; tiny trees."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from gtree import (
    GTreeOpts,
    IMPLS,
    PAGES_BYTES,
    auto_beams,
    build_tree,
    mix_summaries,
    parse_gtree,
    resolve_impl,
    to_leaf_layout,
    token_reads,
    tree_attend,
    tree_read,
)
from gtree import attend as gt_attend
from gtree.budget import RowBudget, head_penalty_leaves, head_rows, log_budget

FP32_TOL = 1e-5
FP16_TOL = 2e-3
SHAPES = [  # (H, N, D, Dv, leaf, fanout): tails (N not a multiple of the leaf), one with none, one leaf, a deep tree
    (2, 1000, 16, 16, 64, 4),
    (2, 300, 8, 6, 16, 4),
    (1, 77, 4, 4, 8, 2),
    (2, 512, 8, 8, 16, 4),
    (1, 5, 4, 4, 8, 2),
    (2, 3000, 8, 8, 16, 2),
]
OPTS = {
    "A": GTreeOpts(jensen_logits=True, jensen_select=True),
    "B8": GTreeOpts(vcorr_rank=8, vcorr_min_level=1),
    "AB8L0": GTreeOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8, vcorr_min_level=0),
}


def kv(h: int, n: int, d: int, dv: int, seed: int):
    """Anisotropic random keys (the Jensen terms matter) and values."""
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g) * torch.linspace(0.5, 1.5, d)
    v = torch.randn(h, n, dv, generator=g)
    return k, v


def make_tree(h: int, n: int, d: int, dv: int, leaf: int, fan: int, layout: str, seed: int = 0, **stats):
    """The tree of kv(...) in the given layout ("leaf" or "token"), with the statistics passed to build_tree."""
    k, v = kv(h, n, d, dv, seed)
    tree = build_tree(k, v, leaf=leaf, fanout=fan, **stats)
    return (to_leaf_layout(tree) if layout == "leaf" else tree), k, v


def queries(h: int, c: int, d: int, seed: int) -> torch.Tensor:
    return torch.randn(h, c, d, generator=torch.Generator().manual_seed(seed))


def run(impl, tree, beams, q, cot, *, chunk=None, budget_fn=None, opts=None, probes=None, bias=None, min_level=0, leaves=()):
    """tree_attend under impl and its backward through cot: (out, scored, exact, dq, the gradients of leaves). budget_fn(q) builds
    the read budget of the call from the queries (so the gradient reaches the head); probes and bias build the learned summaries
    (mix_summaries, of the minimum level min_level), and leaves are the tensors whose gradients are returned."""
    qq = q.clone().requires_grad_(True)
    for t in leaves:
        t.grad = None
    budget = None if budget_fn is None else budget_fn(qq)
    mix = None if probes is None else mix_summaries(tree, probes, bias, min_level=min_level, var=True)
    out, sc, ex, _ = tree_attend(qq, tree, beams, impl=impl, chunk=chunk, budget=budget, opts=opts, mix=mix)
    (out * cot).sum().backward()
    return out.detach(), sc.detach(), ex.detach(), qq.grad, [t.grad for t in leaves]


def assert_same(ref, got, tol: float, what):
    """The same read counts and scores, and the same output and gradients up to tol."""
    assert torch.equal(ref[1], got[1]), ("scored", what)
    assert torch.equal(ref[2], got[2]), ("exact", what)
    assert float((ref[0] - got[0]).abs().max()) < tol, ("out", what)
    assert float((ref[3] - got[3]).abs().max()) < tol, ("dq", what)
    for a, b in zip(ref[4], got[4]):
        assert float((a - b).abs().max()) < tol, ("leaf grad", what)


def exact_attention(q, k, v, scale):
    s = torch.einsum("hcd,hnd->hcn", q, k) * scale
    return torch.einsum("hcn,hnd->hcd", torch.softmax(s, dim=-1), v)


def head_budget(tree, spec, temp, seed=6):
    """A budget_fn of gtree:head with a random learned head (so that the rows differ): the budget of each row is its own."""
    base = log_budget(tree.n_tokens, *spec.head)
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(tree.n_kv, tree.keys.shape[-1], generator=g) * 0.3
    b = torch.randn(tree.n_kv, generator=g) * 0.3

    def fn(qq):
        kr, bud = head_rows(qq, w, b, base, tree.leaf)
        pen = head_penalty_leaves(qq, w, b, base, tree.leaf)
        return RowBudget(k_real=kr, budget=bud, temp=temp, pen_k=pen)

    return fn


# ----------------------------------------------------------------------------------------------- registration and refusals


def test_pages_is_an_opt_in_implementation():
    assert "pages" in IMPLS
    assert resolve_impl("pages", "cpu", True) == "pages" and resolve_impl("pages", "cuda", False) == "pages"
    assert resolve_impl("auto", "cpu", True) == "sdpa" and resolve_impl("auto", "cpu", False) == "gather"
    with pytest.raises(ValueError, match="impl must be one of"):
        resolve_impl("paged", "cpu", True)


def test_a_soft_head_budget_takes_pages_and_gather_still_refuses_it():
    tree, _, _ = make_tree(1, 300, 4, 4, 16, 4, "leaf", seed=1)
    spec = parse_gtree("gtree:head:16:64")
    beams = spec.resolve(tree)
    q = queries(1, 3, 4, seed=2)
    soft = RowBudget(k_real=torch.full((1, 3), 2.0), budget=torch.full((1, 3), 32.0), temp=1.0)
    with pytest.raises(ValueError, match="dense or sdpa"):
        tree_attend(q, tree, beams, impl="gather", budget=soft)
    out, _, exact, _ = tree_attend(q, tree, beams, impl="pages", budget=soft)
    assert out.shape == (1, 3, 4) and bool((exact >= 1).all())


# ----------------------------------------------------------------------------------------------------------- the read sets


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("h,n,d,dv,leaf,fan", SHAPES)
@pytest.mark.parametrize("chunk", [None, 3])
def test_fixed_beams_match_dense_and_sdpa_and_gather(layout, h, n, d, dv, leaf, fan, chunk):
    tree, _, _ = make_tree(h, n, d, dv, leaf, fan, layout, seed=n)
    q = queries(h, 7, d, seed=n + 1)
    cot = queries(h, 7, dv, seed=n + 2)
    for beams in (auto_beams(tree, 0.05), auto_beams(tree, 0.4), (1,) * tree.depth, tree.full_beams()):
        ref = run("dense", tree, beams, q, cot, chunk=chunk)
        for impl in ("pages", "sdpa", "gather"):
            assert_same(ref, run(impl, tree, beams, q, cot, chunk=chunk), FP32_TOL, (impl, beams, chunk))


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("mode", ["gtree:auto:0.1", "gtree:tok:200", "gtree:log:40:256", "gtree:tok:100000"])
def test_the_read_modes_match(layout, mode):
    tree, _, _ = make_tree(2, 2000, 16, 16, 16, 4, layout, seed=3)
    beams = parse_gtree(mode).resolve(tree)
    q, cot = queries(2, 9, 16, seed=4), queries(2, 9, 16, seed=5)
    ref = run("dense", tree, beams, q, cot)
    for impl in ("pages", "sdpa", "gather"):
        assert_same(ref, run(impl, tree, beams, q, cot), FP32_TOL, (impl, mode))


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("mode", ["gtree:mass:0.5", "gtree:mass:0.9:64", "gtree:mass:0.999"])
def test_the_mass_rule_matches(layout, mode):
    tree, _, _ = make_tree(2, 1500, 16, 16, 16, 4, layout, seed=4)
    spec = parse_gtree(mode)
    beams = spec.resolve(tree)
    q, cot = queries(2, 8, 16, seed=7), queries(2, 8, 16, seed=8)

    def budget_fn(qq):
        return RowBudget(mass=spec.mass)

    ref = run("dense", tree, beams, q, cot, budget_fn=budget_fn)
    for impl in ("pages", "sdpa", "gather"):
        assert_same(ref, run(impl, tree, beams, q, cot, budget_fn=budget_fn), FP32_TOL, (impl, mode))


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("temp", [None, 1.0])
def test_the_head_budget_matches_hard_and_soft(layout, temp):
    tree, _, _ = make_tree(2, 2000, 16, 16, 16, 4, layout, seed=5)
    spec = parse_gtree("gtree:head:32:256")
    beams = spec.resolve(tree)
    fn = head_budget(tree, spec, temp)
    q, cot = queries(2, 10, 16, seed=9), queries(2, 10, 16, seed=10)
    ref = run("dense", tree, beams, q, cot, budget_fn=fn)
    impls = ("pages", "sdpa") if temp is not None else ("pages", "sdpa", "gather")
    for impl in impls:
        assert_same(ref, run(impl, tree, beams, q, cot, budget_fn=fn), FP32_TOL, (impl, temp))


@pytest.mark.parametrize("layout", ["leaf", "token"])
def test_the_soft_gates_give_the_same_gradient_to_k_real(layout):
    """The head's continuous leaf count k_real is a leaf tensor here: its gradient through the soft gates (log g on the pages, log
    (1 - g) on the summary terms) is the one of dense and sdpa."""
    tree, _, _ = make_tree(2, 800, 8, 8, 16, 4, layout, seed=7)
    spec = parse_gtree("gtree:head:16:256")
    beams = spec.resolve(tree)
    g = torch.Generator().manual_seed(11)
    kr = (torch.rand(2, 5, generator=g) * 4 + 1).requires_grad_(True)

    def fn(qq):
        return RowBudget(k_real=kr, budget=kr * tree.leaf, temp=1.0, pen_k=kr)

    q, cot = queries(2, 5, 8, seed=12), queries(2, 5, 8, seed=13)
    ref = run("dense", tree, beams, q, cot, budget_fn=fn, leaves=(kr,))
    assert float(ref[4][0].abs().sum()) > 0.0  # the gates do carry a gradient to k_real
    for impl in ("pages", "sdpa"):
        assert_same(ref, run(impl, tree, beams, q, cot, budget_fn=fn, leaves=(kr,)), FP32_TOL, impl)


# ------------------------------------------------------------------------------------------- summaries, corrections, fp16


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("name", list(OPTS))
def test_the_summary_corrections_match(layout, name):
    tree, _, _ = make_tree(2, 1000, 16, 16, 64, 4, layout, seed=8, var=True, vcorr_rank=8, vcorr_min_level=0)
    opts = OPTS[name]
    q, cot = queries(2, 7, 16, seed=14), queries(2, 7, 16, seed=15)
    for beams in (auto_beams(tree, 0.05), auto_beams(tree, 0.4), tree.full_beams()):
        ref = run("dense", tree, beams, q, cot, opts=opts)
        for impl in ("pages", "sdpa", "gather"):
            assert_same(ref, run(impl, tree, beams, q, cot, opts=opts), FP32_TOL, (impl, name, beams))
    spec = parse_gtree("gtree:head:32:256")
    fn = head_budget(tree, spec, 1.0)
    beams = spec.resolve(tree)
    ref = run("dense", tree, beams, q, cot, budget_fn=fn, opts=opts)
    for impl in ("pages", "sdpa"):
        assert_same(ref, run(impl, tree, beams, q, cot, budget_fn=fn, opts=opts), FP32_TOL, (impl, name, "soft"))


@pytest.mark.parametrize("layout", ["leaf", "token"])
@pytest.mark.parametrize("min_level,jensen", [(0, False), (1, True)])
def test_the_learned_summaries_match(layout, min_level, jensen):
    tree, _, _ = make_tree(2, 600, 8, 8, 16, 4, layout, seed=9, var=True)
    m = 3
    g = torch.Generator().manual_seed(10)
    probes = (torch.randn(2, m, 8, generator=g) * 0.5).requires_grad_(True)
    bias = (torch.randn(2, m, generator=g) * 0.3).requires_grad_(True)
    opts = GTreeOpts(jensen_logits=jensen, summary_mix=m, summary_mix_min_level=min_level)
    q, cot = queries(2, 6, 8, seed=16), queries(2, 6, 8, seed=17)
    beams = auto_beams(tree, 0.15)
    ref = run("dense", tree, beams, q, cot, opts=opts, probes=probes, bias=bias, min_level=min_level, leaves=(probes, bias))
    for impl in ("pages", "sdpa", "gather"):
        got = run(impl, tree, beams, q, cot, opts=opts, probes=probes, bias=bias, min_level=min_level, leaves=(probes, bias))
        assert_same(ref, got, FP32_TOL, (impl, min_level, jensen))
    spec = parse_gtree("gtree:head:32:256")
    fn = head_budget(tree, spec, 1.0)
    beams = spec.resolve(tree)
    ref = run("dense", tree, beams, q, cot, budget_fn=fn, opts=opts, probes=probes, bias=bias, min_level=min_level,
              leaves=(probes, bias))
    for impl in ("pages", "sdpa"):
        got = run(impl, tree, beams, q, cot, budget_fn=fn, opts=opts, probes=probes, bias=bias, min_level=min_level,
                  leaves=(probes, bias))
        assert_same(ref, got, FP32_TOL, (impl, "soft", min_level, jensen))


@pytest.mark.parametrize("layout", ["leaf", "token"])
def test_fp16_keys_match_dense_and_sdpa(layout):
    k, v = kv(2, 700, 16, 16, seed=18)
    tree = build_tree(k.half(), v.half(), leaf=16, fanout=4)
    tree = to_leaf_layout(tree) if layout == "leaf" else tree
    assert tree.keys.dtype == torch.float16
    q, cot = queries(2, 6, 16, seed=19), queries(2, 6, 16, seed=20)
    beams = auto_beams(tree, 0.2)
    ref = run("dense", tree, beams, q, cot)
    for impl in ("pages", "sdpa"):
        assert_same(ref, run(impl, tree, beams, q, cot), FP16_TOL, impl)


def test_token_and_leaf_layouts_give_the_same_pages_output():
    token, _, _ = make_tree(2, 900, 8, 8, 16, 4, "token", seed=21)
    leaf = to_leaf_layout(token)
    q, cot = queries(2, 8, 8, seed=22), queries(2, 8, 8, seed=23)
    beams = auto_beams(token, 0.2)
    a = run("pages", token, beams, q, cot)
    b = run("pages", leaf, beams, q, cot)
    assert_same(a, b, FP32_TOL, "layouts")


# ----------------------------------------------------------------------------------------------- exactness and the pages read


@pytest.mark.parametrize("layout", ["leaf", "token"])
def test_full_beams_are_exact_attention_under_pages(layout):
    tree, k, v = make_tree(2, 1000, 16, 16, 64, 16, layout, seed=24, var=True, vcorr_rank=8, vcorr_min_level=0)
    q = queries(2, 6, 16, seed=25)
    ref = exact_attention(q, k, v, 16 ** -0.5)
    for opts in (None, OPTS["AB8L0"]):
        out, _, exact, _ = tree_attend(q, tree, tree.full_beams(), impl="pages", opts=opts)
        assert torch.allclose(out, ref, atol=1e-5), opts
        assert torch.equal(exact, torch.full_like(exact, 1000))


def row_owner(tree) -> torch.Tensor:
    """[H, N] long: the leaf of every row of the tree's keys (the token rows of the token layout, the store rows of the leaf layout);
    -1 for a row that no leaf holds."""
    tok = tree.levels[0].tok  # [H, L, leaf]
    h, n_leaves, leaf = tok.shape
    n = tree.n_tokens
    lid = torch.arange(n_leaves)[None, :, None].expand(h, n_leaves, leaf).reshape(h, -1)
    flat = tok.reshape(h, -1)
    dest = torch.where(flat >= 0, flat, torch.full_like(flat, n))
    return torch.full((h, n + 1), -1, dtype=torch.long).scatter(1, dest, lid)[:, :n]


@pytest.mark.parametrize("layout", ["leaf", "token"])
def test_pages_read_only_the_pages_the_rows_keep(layout):
    """The keys and values of every row that no row keeps are replaced by huge finite values: they enter the softmax with weight
    exactly zero, so the output does not move (dense, which reads every row, does move)."""
    tree, _, _ = make_tree(2, 900, 8, 8, 16, 4, layout, seed=26)
    beams = auto_beams(tree, 0.1)
    q = queries(2, 6, 8, seed=27)
    kept, _, _ = tree_read(q, tree, beams)  # [H, C, L]: the leaves the rows keep
    read_leaf = kept.any(1)  # [H, L]
    owner = row_owner(tree)
    unread = (owner < 0) | ~read_leaf.gather(1, owner.clamp_min(0))  # [H, N]
    keys = tree.keys.detach().clone()
    vals = tree.values.detach().clone()
    keys[unread] = 1e30
    vals[unread] = 1e30
    poisoned = replace(tree, keys=keys, values=vals, sdpa={})
    assert bool(unread.any())
    clean = tree_attend(q, tree, beams, impl="pages")[0]
    got = tree_attend(q, poisoned, beams, impl="pages")[0]
    assert bool(torch.isfinite(got).all()) and float((got - clean).abs().max()) < 1e-6
    dense = tree_attend(q, poisoned, beams, impl="dense")[0]
    assert not torch.allclose(dense, clean, atol=1e-3)  # the poison is real: dense reads it


def test_the_default_chunk_is_bounded_by_pages_bytes(monkeypatch):
    tree, _, _ = make_tree(2, 800, 16, 16, 16, 4, "leaf", seed=28)
    beams = auto_beams(tree, 0.2)
    q = queries(2, 40, 16, seed=29)
    sizes = []
    real = gt_attend._pages_chunk

    def spy(qh, *args, **kwargs):
        sizes.append(int(qh.shape[1]))
        return real(qh, *args, **kwargs)

    monkeypatch.setattr(gt_attend, "_pages_chunk", spy)
    row_bytes = 2 * beams[-1] * tree.leaf * (16 + 16) * 4  # float32 pages of one row, over the two KV heads
    monkeypatch.setattr(gt_attend, "PAGES_BYTES", 5 * row_bytes)
    small = tree_attend(q, tree, beams, impl="pages", chunk=1000)[0]
    assert max(sizes) == 5 and sum(sizes) == 40
    sizes.clear()
    monkeypatch.setattr(gt_attend, "PAGES_BYTES", PAGES_BYTES)
    big = tree_attend(q, tree, beams, impl="pages")[0]
    assert sizes == [40]
    assert float((small - big).abs().max()) < 1e-6
