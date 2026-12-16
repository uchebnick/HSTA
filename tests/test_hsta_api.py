"""Smoke and API tests for the top-level `hsta` package aliases and `hsta:*` spec parser."""

from __future__ import annotations

import torch

import gtree
import hsta


def test_hsta_aliases_and_spec_parsing():
    assert hsta.HSTATree is gtree.GTree
    assert hsta.HSTAOpts is gtree.GTreeOpts
    assert hsta.hsta_attend is gtree.tree_attend
    assert hsta.hsta_attend_lse is gtree.tree_attend_lse
    assert hsta.split_hsta_attend is gtree.split_tree_attend

    assert hsta.parse_hsta("hsta:auto:0.1") == hsta.parse_gtree("gtree:auto:0.1")
    assert hsta.parse_hsta("hsta:tok:512") == hsta.parse_gtree("gtree:tok:512")
    assert hsta.parse_hsta("hsta:log:128:2048") == hsta.parse_gtree("gtree:log:128:2048")
    assert hsta.parse_hsta("hsta:mass:0.9:2048") == hsta.parse_gtree("gtree:mass:0.9:2048")
    assert hsta.parse_hsta("hsta:head:128:2048:1024") == hsta.parse_gtree("gtree:head:128:2048:1024")
    assert hsta.parse_hsta("hsta:2,4") == hsta.parse_gtree("gtree:2,4")


def test_hsta_end_to_end_forward_backward_and_lse():
    torch.manual_seed(0)
    k = torch.randn(2, 256, 16)
    v = torch.randn(2, 256, 16)
    tree = hsta.to_leaf_layout(hsta.build_tree(k, v, leaf=16, fanout=4, var=True, vcorr_rank=4))
    q = torch.randn(2, 8, 16, requires_grad=True)
    beams = hsta.parse_hsta("hsta:2,4").resolve(tree)
    opts = hsta.HSTAOpts(jensen_logits=True, jensen_select=True, vcorr_rank=4)

    out, scored, exact, _ = hsta.hsta_attend(q, tree, beams)
    out2, lse2, scored2, exact2 = hsta.hsta_attend_lse(q, tree, beams)
    assert torch.allclose(out, out2, atol=1e-5)
    assert torch.equal(scored, scored2)
    assert torch.equal(exact, exact2)
    assert torch.isfinite(lse2).all()

    out_opts, _, _, _ = hsta.hsta_attend(q, tree, beams, opts=opts)
    (out_opts.sum() + out2.sum()).backward()
    assert q.grad is not None and torch.isfinite(q.grad).all() and q.grad.abs().sum() > 0


def test_split_hsta_attend_ref_matches_hsta_attend():
    torch.manual_seed(1)
    k = torch.randn(2, 512, 16)
    v = torch.randn(2, 512, 16)
    tree = hsta.to_leaf_layout(hsta.build_tree(k, v, leaf=32, fanout=4))
    q = torch.randn(2, 6, 16)
    beams = hsta.parse_hsta("hsta:2,4").resolve(tree)
    out_ref, _, _, _ = hsta.hsta_attend(q, tree, beams, impl="gather")
    out_split, _, _, _ = hsta.split_hsta_attend(q, tree, beams, impl="split_ref")
    assert torch.allclose(out_ref, out_split, atol=1e-5)
