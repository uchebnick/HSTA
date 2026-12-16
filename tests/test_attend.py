"""Tests for gtree.attend: the beam search and the tree cross attention (full beams equal exact attention, every token
represented once, chunking, the gather, dense and sdpa implementations and their gradients, the sdpa constants and mask
budget, the read sets and the leaf layout). CPU, fast."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch

from gtree import (
    GTree,
    auto_beams,
    build_tree,
    resolve_impl,
    to_leaf_layout,
    token_reads,
    tree_attend,
    tree_cross_attention,
    tree_read,
)
from gtree import attend as gt_attend, tree as gt_tree


def exact_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """q [H, C, D], k [H, N, D], v [H, N, Dv]: softmax over all N keys of every row."""
    s = torch.einsum("hcd,hnd->hcn", q, k) * scale
    return torch.einsum("hcn,hnd->hcd", torch.softmax(s, dim=-1), v)


def random_kv(h: int, n: int, d: int, dv: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g)
    v = torch.randn(h, n, d if dv is None else dv, generator=g)
    return k, v


# -------------------------------------------------------------------------------------------- traversal and attention


@pytest.mark.parametrize("h,n,d,leaf,fan,c", [(2, 1000, 16, 64, 16, 7), (2, 4100, 16, 64, 16, 5),
                                               (2, 300, 8, 16, 4, 9), (1, 37, 4, 8, 4, 3)])
def test_full_beams_equal_exact_attention(h, n, d, leaf, fan, c):
    k, v = random_kv(h, n, d, seed=n)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n + 1))
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    out, scored, exact, _ = tree_attend(q, tree, tree.full_beams(), chunk=4)
    ref = exact_attention(q, k, v, d ** -0.5)
    assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max())
    assert torch.equal(exact, torch.full_like(exact, n))  # every token read exactly


def test_every_token_is_represented_exactly_once_for_any_beam():
    """Values are one-hot token ids, so the output of a token dimension is the mass that token receives. It must equal
    the mass from the definition: exp(logit) / Z for an exact token, exp(logit_node) / Z / count for a token under a
    summary node, with the summary nodes the scored-but-not-kept children of the kept nodes at each level."""
    h, n, d = 2, 300, 8
    k, _ = random_kv(h, n, d, seed=5)
    q = torch.randn(h, 4, d, generator=torch.Generator().manual_seed(9))
    v_onehot = torch.eye(n)[None].expand(h, n, n).contiguous()
    tree = build_tree(k, v_onehot, leaf=16, fanout=4)
    scale = d ** -0.5
    for beams in [auto_beams(tree, 0.1), tuple(max(1, b // 2) for b in tree.full_beams()), (1,) * tree.depth]:
        out, _, _, sets = tree_attend(q, tree, beams, scale=scale, keep_sets=True)
        ref = _reference_masses(q, tree, beams, scale, sets, k)
        assert torch.allclose(out, ref, atol=1e-5), float((out - ref).abs().max())
        assert torch.allclose(out.sum(-1), torch.ones_like(out.sum(-1)), atol=1e-5)
        assert bool((out > 0).all()), "every context token gets some mass"


def _reference_masses(q, tree: GTree, beams, scale, sets, k):
    """Token masses [H, C, N] from the definition, given the kept node sets of tree_attend."""
    h, c, _ = q.shape
    n, f, depth = tree.n_tokens, tree.fanout, tree.depth
    ref = torch.zeros(h, c, n)
    tok0 = tree.levels[0].tok
    for hh in range(h):
        leaf_of = {}
        for j in range(tok0.shape[1]):
            for t in tok0[hh, j].tolist():
                if t >= 0:
                    leaf_of[t] = j
        for cc in range(c):
            kept_prev = None
            summaries = []  # (level, node, logit)
            for i, b in enumerate(beams):
                lvl = depth - 1 - i
                lv = tree.levels[lvl]
                cand = list(range(lv.count.shape[1])) if kept_prev is None else [
                    j * f + ff for j in kept_prev for ff in range(f)]
                kept_now = {int(x) for x in sets[i][hh, cc].tolist()}
                for x in cand:
                    if int(lv.count[hh, x]) > 0 and x not in kept_now:
                        logit = scale * float(q[hh, cc] @ lv.mean_k[hh, x]) + math.log(int(lv.count[hh, x]))
                        summaries.append((lvl, x, logit))
                kept_prev = sorted(kept_now)
            kept_leaves = set(kept_prev)
            exact_tokens = [t for t, j in leaf_of.items() if j in kept_leaves]
            logits = [scale * float(q[hh, cc] @ k[hh, t]) for t in exact_tokens] + [s[2] for s in summaries]
            z = torch.logsumexp(torch.tensor(logits, dtype=torch.float64), 0).exp().item()
            for t in exact_tokens:
                ref[hh, cc, t] = math.exp(scale * float(q[hh, cc] @ k[hh, t]) - math.log(z))
            for lvl, x, logit in summaries:
                members = [t for t, j in leaf_of.items() if j // (f ** lvl) == x]
                for t in members:
                    ref[hh, cc, t] += math.exp(logit - math.log(z)) / len(members)
    return ref


def test_chunking_does_not_change_the_result_and_grad_reaches_queries_only():
    h, n, d = 2, 500, 8
    k, v = random_kv(h, n, d, seed=7)
    tree = build_tree(k, v, leaf=16, fanout=4)
    beams = auto_beams(tree, 0.15)
    q = torch.randn(h, 9, d, generator=torch.Generator().manual_seed(2), requires_grad=True)
    out1, sc1, ex1, _ = tree_attend(q, tree, beams, chunk=2)
    out2, sc2, ex2, _ = tree_attend(q, tree, beams, chunk=64)
    assert torch.allclose(out1, out2, atol=1e-6)
    assert torch.equal(sc1, sc2) and torch.equal(ex1, ex2)
    k_grad = torch.randn(h, n, d, requires_grad=True)
    tree_k = build_tree(k_grad, v, leaf=16, fanout=4)  # keys with autograd on: the tree itself carries no gradient
    out3, _, _, _ = tree_attend(q, tree_k, beams)
    out3.sum().backward()
    assert q.grad is not None and float(q.grad.abs().sum()) > 0
    assert k_grad.grad is None


def test_grouped_query_form_matches_per_head_form():
    h_kv, g, n, d = 2, 2, 200, 8
    k, v = random_kv(h_kv, n, d, seed=4)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(5, h_kv * g, d, generator=torch.Generator().manual_seed(6))
    out, scored, exact = tree_cross_attention(q, tree, tree.full_beams())
    assert out.shape == (5, h_kv * g, d) and scored.shape == (5, h_kv * g)
    ref = exact_attention(q.reshape(5, h_kv, g, d).permute(1, 0, 2, 3).reshape(h_kv, 5 * g, d), k, v, d ** -0.5)
    ref = ref.reshape(h_kv, 5, g, d).permute(1, 0, 2, 3).reshape(5, h_kv * g, d)
    assert torch.allclose(out, ref, atol=1e-5)


def _attend_grad(q: torch.Tensor, tree: GTree, beams, impl: str, cot: torch.Tensor, chunk=None):
    qq = q.detach().clone().requires_grad_(True)
    out, sc, ex, _ = tree_attend(qq, tree, beams, chunk=chunk, impl=impl)
    (out * cot).sum().backward()
    return out.detach(), sc, ex, qq.grad


@pytest.mark.parametrize("h,n,d,leaf,fan,c", [(2, 1000, 16, 64, 16, 7), (2, 300, 8, 16, 4, 9), (1, 37, 4, 8, 4, 3)])
def test_dense_masked_equals_gather_for_any_beam(h, n, d, leaf, fan, c):
    """Padding is in every case (a tail leaf, count-0 leaves, -1 slots): the dense form must give the gathers' output,
    read statistics and query gradient, and its chunking must not matter."""
    k, v = random_kv(h, n, d, seed=n + 3)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n))
    cot = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n + 5))
    for beams in [auto_beams(tree, 0.05), auto_beams(tree, 0.4), (1,) * tree.depth, tree.full_beams()]:
        g_out, g_sc, g_ex, g_q = _attend_grad(q, tree, beams, "gather", cot)
        for chunk in (3, 1000):
            d_out, d_sc, d_ex, d_q = _attend_grad(q, tree, beams, "dense", cot, chunk=chunk)
            assert float((d_out - g_out).abs().max()) < 1e-5, beams
            assert float((d_q - g_q).abs().max()) < 1e-5, beams
            assert torch.equal(d_sc, g_sc) and torch.equal(d_ex, g_ex)
    full_out, _, _, _ = tree_attend(q, tree, tree.full_beams(), impl="dense")
    assert torch.allclose(full_out, exact_attention(q, k, v, d ** -0.5), atol=1e-5)


def test_dense_masked_grouped_query_on_qwen_shaped_anisotropic_keys():
    """Qwen3-0.6B shapes: 8 KV heads, 2 query heads per KV head, head dim 128, keys with a large common direction (as real
    keys have) and clusters, a context that is not a multiple of the leaf size."""
    h_kv, g, n, d, r = 8, 2, 2000, 128, 12
    gen = torch.Generator().manual_seed(21)
    common = torch.randn(h_kv, 1, d, generator=gen) * 3.0
    centres = torch.randn(h_kv, 8, d, generator=gen) * 1.5
    labels = torch.randint(0, 8, (h_kv, n), generator=gen)
    k = common + torch.gather(centres, 1, labels[..., None].expand(-1, -1, d)) + torch.randn(h_kv, n, d, generator=gen)
    v = torch.randn(h_kv, n, d, generator=gen)
    tree = build_tree(k, v, leaf=64, fanout=16)
    assert tree.depth == 2
    q = torch.randn(r, h_kv * g, d, generator=torch.Generator().manual_seed(4))
    for beams in [(2, 5), auto_beams(tree, 0.1)]:
        outs = {}
        for impl in ("gather", "dense"):
            qq = q.clone().requires_grad_(True)
            out, sc, ex = tree_cross_attention(qq, tree, beams, impl=impl)
            out.square().sum().backward()
            outs[impl] = (out.detach(), sc, ex, qq.grad)
        (go, gs, ge, gg), (do, ds, de, dg) = outs["gather"], outs["dense"]
        assert float((do - go).abs().max()) < 1e-5 and float((dg - gg).abs().max()) < 1e-5, beams
        assert torch.equal(ds, gs) and torch.equal(de, ge)


def test_resolve_impl_is_sdpa_under_autograd_and_gather_otherwise():
    for device in ("cuda", "mps", "cpu"):
        assert resolve_impl("auto", device, True) == "sdpa"
        assert resolve_impl("auto", device, False) == "gather"
    assert resolve_impl("gather", "cuda", True) == "gather" and resolve_impl("dense", "cpu", False) == "dense"
    assert resolve_impl("sdpa", "cpu", False) == "sdpa"
    with pytest.raises(ValueError):
        resolve_impl("fast", "cpu", True)


def test_dense_masked_under_no_grad_matches_gather():
    k, v = random_kv(2, 500, 8, seed=12)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(2, 6, 8, generator=torch.Generator().manual_seed(1))
    beams = auto_beams(tree, 0.2)
    with torch.no_grad():
        a, sa, ea, _ = tree_attend(q, tree, beams, impl="gather")
        b, sb, eb, _ = tree_attend(q, tree, beams, impl="dense")
    assert float((a - b).abs().max()) < 1e-5 and torch.equal(sa, sb) and torch.equal(ea, eb)


# ------------------------------------------------------------------------------------------------------ the sdpa form


@pytest.mark.parametrize("h,n,d,leaf,fan,c", [(2, 1000, 16, 64, 16, 7), (2, 300, 8, 16, 4, 9), (1, 37, 4, 8, 4, 3),
                                               (2, 4100, 16, 64, 16, 5)])
def test_sdpa_equals_gather_for_any_beam(h, n, d, leaf, fan, c, monkeypatch):
    """One masked scaled-dot-product attention per chunk must give the gathers' output, read statistics and query
    gradient, for summary-heavy, full and single-leaf beams, with padding, and whatever the chunk."""
    k, v = random_kv(h, n, d, seed=n + 7)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    q = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n + 2))
    cot = torch.randn(h, c, d, generator=torch.Generator().manual_seed(n + 9))
    calls = []
    real = gt_attend._sdpa_chunk

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(gt_attend, "_sdpa_chunk", counting)
    for beams in [auto_beams(tree, 0.05), auto_beams(tree, 0.4), (1,) * tree.depth, tree.full_beams()]:
        g_out, g_sc, g_ex, g_q = _attend_grad(q, tree, beams, "gather", cot)
        for chunk in (3, 1000):
            s_out, s_sc, s_ex, s_q = _attend_grad(q, tree, beams, "sdpa", cot, chunk=chunk)
            assert float((s_out - g_out).abs().max()) < 1e-5, beams
            assert float((s_q - g_q).abs().max()) < 1e-5, beams
            assert torch.equal(s_sc, g_sc) and torch.equal(s_ex, g_ex)
    assert len(calls) > 0
    full_out, _, _, _ = tree_attend(q, tree, tree.full_beams(), impl="sdpa")
    assert torch.allclose(full_out, exact_attention(q, k, v, d ** -0.5), atol=1e-5)


def test_sdpa_grouped_query_on_qwen_shaped_anisotropic_keys():
    h_kv, g, n, d, r = 8, 2, 2000, 128, 12
    gen = torch.Generator().manual_seed(21)
    common = torch.randn(h_kv, 1, d, generator=gen) * 3.0
    centres = torch.randn(h_kv, 8, d, generator=gen) * 1.5
    labels = torch.randint(0, 8, (h_kv, n), generator=gen)
    k = common + torch.gather(centres, 1, labels[..., None].expand(-1, -1, d)) + torch.randn(h_kv, n, d, generator=gen)
    v = torch.randn(h_kv, n, d, generator=gen)
    tree = build_tree(k, v, leaf=64, fanout=16)
    q = torch.randn(r, h_kv * g, d, generator=torch.Generator().manual_seed(4))
    for beams in [(2, 5), auto_beams(tree, 0.1)]:
        outs = {}
        for impl in ("gather", "sdpa"):
            qq = q.clone().requires_grad_(True)
            out, sc, ex = tree_cross_attention(qq, tree, beams, impl=impl)
            out.square().sum().backward()
            outs[impl] = (out.detach(), sc, ex, qq.grad)
        (go, gs, ge, gg), (so, ss, se, sg) = outs["gather"], outs["sdpa"]
        assert float((so - go).abs().max()) < 1e-5 and float((sg - gg).abs().max()) < 1e-5, beams
        assert torch.equal(ss, gs) and torch.equal(se, ge)


def test_sdpa_mask_budget_caps_the_rows_of_a_chunk(monkeypatch):
    """The mask of a chunk (rows x KV heads x padded keys, in the keys' dtype) stays within SDPA_MASK_BYTES: a chunk
    asked for more rows is capped, and the result does not depend on the chunking."""
    h, n, d = 2, 300, 8
    k, v = random_kv(h, n, d, seed=3)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(h, 9, d, generator=torch.Generator().manual_seed(5))
    beams = auto_beams(tree, 0.2)
    consts = gt_tree._sdpa_consts(tree, k.dtype)
    row_bytes = h * consts.keys.shape[1] * consts.keys.element_size()
    monkeypatch.setattr(gt_attend, "SDPA_MASK_BYTES", 3 * row_bytes)  # three rows per chunk at most
    calls = []
    real = gt_attend._sdpa_chunk

    def counting(qh, *args, **kwargs):
        calls.append(int(qh.shape[1]))
        return real(qh, *args, **kwargs)

    monkeypatch.setattr(gt_attend, "_sdpa_chunk", counting)
    out, _, _, _ = tree_attend(q, tree, beams, impl="sdpa")
    assert calls == [3, 3, 3]
    calls.clear()
    out_big, _, _, _ = tree_attend(q, tree, beams, impl="sdpa", chunk=1000)
    assert calls == [3, 3, 3] and torch.allclose(out, out_big, atol=1e-6)
    ref, _, _, _ = tree_attend(q, tree, beams, impl="gather")
    assert torch.allclose(out, ref, atol=1e-5)


def test_sdpa_constants_are_built_once_per_tree_and_dtype_and_keys_get_no_gradient():
    h, n, d = 2, 200, 8
    k, v = random_kv(h, n, d, seed=8)
    k_grad = k.clone().requires_grad_(True)
    tree = build_tree(k_grad, v, leaf=16, fanout=4)
    beams = auto_beams(tree, 0.3)
    q = torch.randn(h, 5, d, generator=torch.Generator().manual_seed(2), requires_grad=True)
    out, _, _, _ = tree_attend(q, tree, beams, impl="sdpa")
    first = tree.sdpa[k.dtype]
    out.sum().backward()
    assert k_grad.grad is None and q.grad is not None and float(q.grad.abs().sum()) > 0
    tree_attend(q.detach(), tree, beams, impl="sdpa")
    assert tree.sdpa[k.dtype] is first  # the same constants: built once
    assert tuple(first.keys.shape) == (h, first.keys.shape[1], d) and first.keys.shape[1] % gt_tree.SDPA_ALIGN == 0
    # the dense form also keeps the keys out of the graph
    dq = q.detach().clone().requires_grad_(True)
    tree_attend(dq, tree, beams, impl="dense")[0].sum().backward()
    assert k_grad.grad is None and dq.grad is not None


def test_sdpa_in_float16_is_close_to_the_float32_gathers():
    """The keys, values and queries in float16 (the cuda decider's dtype), with the masked softmax in float16: close to
    the float32 gathers, and finite gradients."""
    h, n, d = 2, 700, 16
    k, v = random_kv(h, n, d, seed=6)
    tree = build_tree(k, v, leaf=32, fanout=4)
    beams = auto_beams(tree, 0.2)
    q = torch.randn(h, 6, d, generator=torch.Generator().manual_seed(4))
    ref, _, _, _ = tree_attend(q, tree, beams, impl="gather")
    tree16 = replace(tree, keys=k.half(), values=v.half(), sdpa={})  # the same tree (same selections), half keys
    qq = q.half().requires_grad_(True)
    out, _, _, _ = tree_attend(qq, tree16, beams, impl="sdpa")
    out.float().square().sum().backward()
    assert out.dtype == torch.float32 and bool(torch.isfinite(out).all()) and bool(torch.isfinite(qq.grad).all())
    assert float((out.detach() - ref).abs().max()) < 2e-2


def test_a_row_without_an_exact_token_is_refused(monkeypatch):
    """A beam that keeps only padding leaves gives a row with no finite logit: every implementation refuses it."""
    k, v = random_kv(1, 37, 4, seed=2)
    tree = build_tree(k, v, leaf=8, fanout=16)  # 5 full-or-tail leaves, padded to 8; leaves 5..7 are empty
    assert tree.depth == 1 and int(tree.levels[0].count[0, 7]) == 0
    empty = 7

    def fake_beam(qh, tree_, beams, scale, keep_sets):
        h, c, _ = qh.shape
        cand = torch.arange(tree_.levels[0].count.shape[1]).expand(h, c, -1)
        return gt_attend._Beam(cands=[cand], logits=[torch.full(cand.shape, gt_attend.NEG)],
                                summary=[torch.zeros(cand.shape, dtype=torch.bool)],
                                kept=torch.full((h, c, 1), empty, dtype=torch.long),
                                scored=torch.zeros(h, c, dtype=torch.long), sets=None)

    monkeypatch.setattr(gt_attend, "_beam", fake_beam)
    q = torch.randn(1, 3, 4)
    for impl in ("gather", "dense", "sdpa"):
        with pytest.raises(RuntimeError, match="no exact token"):
            tree_attend(q, tree, (1,), impl=impl)


def test_auto_runs_sdpa_under_autograd_and_gather_under_no_grad(monkeypatch):
    k, v = random_kv(2, 400, 8, seed=9)
    tree = build_tree(k, v, leaf=16, fanout=4)
    beams = auto_beams(tree, 0.2)
    calls = []
    real = gt_attend._sdpa_chunk

    def counting(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(gt_attend, "_sdpa_chunk", counting)
    q = torch.randn(2, 4, 8, requires_grad=True)
    tree_attend(q, tree, beams)
    assert len(calls) == 1
    with torch.no_grad():
        tree_attend(q.detach(), tree, beams)
    assert len(calls) == 1


def test_tree_read_is_the_selection_of_tree_attend_and_token_reads_are_its_leaves_tokens():
    """The read set a reader uses (tree_read's kept leaves, token_reads' tokens) is the selection tree_attend makes: the
    same kept leaves, scored candidates and exact tokens, and the tokens of the kept leaves and of no other."""
    k, v = random_kv(2, 300, 8, dv=4, seed=14)
    tree = build_tree(k, v, leaf=16, fanout=4)
    q = torch.randn(2, 5, 8, generator=torch.Generator().manual_seed(14))
    beams = auto_beams(tree, 0.2)
    _, scored_ref, exact_ref, sets = tree_attend(q, tree, beams, keep_sets=True)
    kept, scored, exact = tree_read(q, tree, beams)
    assert torch.equal(scored, scored_ref) and torch.equal(exact, exact_ref)
    ref_kept = torch.zeros_like(kept)
    ref_kept.scatter_(2, sets[-1], True)
    assert torch.equal(kept, ref_kept)
    reads = token_reads(tree, kept)
    assert reads.shape == (2, 5, 300) and torch.equal(reads.sum(-1), exact_ref)
    for h in range(2):
        for c in range(5):
            leaves = torch.nonzero(kept[h, c]).squeeze(-1).tolist()
            tokens = {int(t) for leaf in leaves for t in tree.levels[0].tok[h, leaf].tolist() if t >= 0}
            assert set(torch.nonzero(reads[h, c]).squeeze(-1).tolist()) == tokens


def test_leaf_layout_gives_the_token_order_attention_and_the_same_reads():
    """A tree in leaf layout (its rows are the leaf order, GTree.order gives the token of each) reads the same leaves
    and gives the same attention for every implementation, and its read sets map back to the token order."""
    h, n, d = 2, 300, 8
    k, v = random_kv(h, n, d, seed=12)
    tree = build_tree(k, v, leaf=16, fanout=4)
    lt = to_leaf_layout(tree)
    assert lt.order is not None and tuple(lt.keys.shape) == (h, n, d) and lt.n_tokens == n
    assert torch.equal(lt.order.sort(dim=1).values, torch.arange(n).expand(h, n))
    q = torch.randn(h, 9, d, generator=torch.Generator().manual_seed(3))
    beams = auto_beams(tree, 0.25)
    assert beams == auto_beams(lt, 0.25)
    for impl in ("gather", "dense", "sdpa"):
        a, sa, ea, _ = tree_attend(q, tree, beams, impl=impl)
        b, sb, eb, _ = tree_attend(q, lt, beams, impl=impl)
        assert torch.allclose(a, b, atol=1e-5) and torch.equal(sa, sb) and torch.equal(ea, eb), impl
    kept_a, _, _ = tree_read(q, tree, beams)
    kept_b, _, _ = tree_read(q, lt, beams)
    reads_a = token_reads(tree, kept_a)
    reads_b = token_reads(lt, kept_b)
    back = torch.zeros_like(reads_b).scatter(2, lt.order[:, None, :].expand_as(reads_b), reads_b)
    assert torch.equal(reads_a, back)
