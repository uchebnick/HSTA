"""Tests for gtree.tree: the balanced centroid tree (the build invariants, determinism and bad shapes) and the query-aware
splits ("keys", "qmean", "qcov") with their statistics. CPU, fast."""

from __future__ import annotations

import math

import pytest
import torch

from gtree import build_tree, layer_qstats, leaf_cosine, load_qstats


def random_kv(h: int, n: int, d: int, dv: int | None = None, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    k = torch.randn(h, n, d, generator=g)
    v = torch.randn(h, n, d if dv is None else dv, generator=g)
    return k, v


# ------------------------------------------------------------------------------------------------------------ the build


@pytest.mark.parametrize("h,n,d,leaf,fan", [(2, 1000, 16, 64, 16), (3, 4096, 8, 64, 16), (1, 50, 4, 8, 4),
                                             (2, 257, 8, 16, 4), (1, 3, 4, 2, 2)])
def test_build_invariants_every_token_in_one_leaf_with_exact_statistics(h, n, d, leaf, fan):
    k, v = random_kv(h, n, d, dv=5, seed=h + n)
    tree = build_tree(k, v, leaf=leaf, fanout=fan)
    lv0 = tree.levels[0]
    for hh in range(h):
        toks = lv0.tok[hh].reshape(-1)
        real = toks[toks >= 0]
        assert torch.equal(real.sort().values, torch.arange(n)), "each token sits in exactly one leaf slot"
    # leaves: counts, means and the balance (every real leaf holds leaf tokens but the tail)
    occ = (lv0.tok >= 0).sum(-1)
    assert int(occ.max()) <= leaf
    assert int((occ > 0).sum(-1).min()) == math.ceil(n / leaf)
    for hh in range(h):
        for j in range(lv0.count.shape[1]):
            members = lv0.tok[hh, j][lv0.tok[hh, j] >= 0]
            assert int(lv0.count[hh, j]) == members.numel()
            if members.numel():
                assert torch.allclose(lv0.mean_k[hh, j], k[hh, members].mean(0), atol=1e-5)
                assert torch.allclose(lv0.mean_v[hh, j], v[hh, members].mean(0), atol=1e-5)
                radius = (k[hh, members] - lv0.mean_k[hh, j]).norm(dim=-1).max()
                assert float(lv0.radius[hh, j]) == pytest.approx(float(radius), abs=1e-5)
    # upper levels: node j covers the children j * fanout ... j * fanout + fanout - 1 of the level below
    for li in range(1, tree.depth):
        lo, up = tree.levels[li - 1], tree.levels[li]
        for hh in range(h):
            for j in range(up.count.shape[1]):
                kids = slice(j * fan, j * fan + fan)
                c = lo.count[hh, kids].double()
                assert int(up.count[hh, j]) == int(c.sum())
                if c.sum() > 0:
                    mean = (lo.mean_k[hh, kids].double() * c[:, None]).sum(0) / c.sum()
                    assert torch.allclose(up.mean_k[hh, j].double(), mean, atol=1e-4)
                    assert float(up.radius[hh, j]) + 1e-5 >= float(
                        ((lo.mean_k[hh, kids] - up.mean_k[hh, j]).norm(dim=-1) + lo.radius[hh, kids])[c > 0].max())
    assert tree.levels[-1].count.shape[1] <= fan
    assert tree.n_tokens == n and tree.depth >= 1


def test_build_is_deterministic_and_clusters_semantically():
    """Keys drawn around a few far-apart centres: leaves share directions much more than random groups do."""
    g = torch.Generator().manual_seed(3)
    centres = torch.randn(8, 16, generator=g) * 4.0
    labels = torch.randint(0, 8, (2048,), generator=g)
    k = (centres[labels] + torch.randn(2048, 16, generator=g))[None]
    v = torch.randn(1, 2048, 4, generator=g)
    a = build_tree(k, v, leaf=32, fanout=8, seed=1)
    b = build_tree(k, v, leaf=32, fanout=8, seed=1)
    assert torch.equal(a.levels[0].tok, b.levels[0].tok)
    q = leaf_cosine(a, n_pairs=2000)
    assert q["within"] > q["random"] + 0.5, q


def test_build_refuses_bad_shapes_and_empty_contexts():
    with pytest.raises(ValueError):
        build_tree(torch.zeros(1, 0, 4), torch.zeros(1, 0, 4))
    with pytest.raises(ValueError):
        build_tree(torch.zeros(2, 8, 4), torch.zeros(2, 7, 4))
    with pytest.raises(ValueError):
        build_tree(torch.zeros(1, 8, 4), torch.zeros(1, 8, 4), leaf=0)


def _kv(h: int, n: int, d: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(h, n, d, generator=g), torch.randn(h, n, d, generator=g)


def _moment(h: int, d: int, rows: int = 400, seed: int = 1) -> torch.Tensor:
    """[H, D, D] second moments of random query rows (float64 in, float32 out)."""
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(h, rows, d, generator=g, dtype=torch.float64)
    return (torch.einsum("hcd,hce->hde", q, q) / rows).float()


def _leaves(tree, head: int = 0):
    """The token ids of every non-empty leaf of one head, in leaf order."""
    tok = tree.levels[0].tok[head]
    return [row[row >= 0].tolist() for row in tok if bool((row >= 0).any())]


def _within_query_variance(tree, keys: torch.Tensor, m: torch.Tensor) -> float:
    """The query-averaged within-leaf variance of the logits of one head, sum over leaves of count * tr(M C_leaf) / N, where
    C_leaf is the covariance of the leaf's keys and M the query second moment: E_q[Var_leaf(q . k)] per token."""
    total, n = 0.0, 0
    for members in _leaves(tree):
        x = keys[0, members].double()
        c = x - x.mean(0, keepdim=True)
        cov = c.T @ c / len(members)
        total += len(members) * float(torch.trace(m[0].double() @ cov))
        n += len(members)
    return total / n


# ---------------------------------------------------------------------------------------------------- the splits of build_tree


def test_keys_split_is_the_default_and_ignores_query_statistics():
    k, v = _kv(2, 300, 16)
    plain = build_tree(k, v, leaf=8, fanout=4)
    keyed = build_tree(k, v, leaf=8, fanout=4, split="keys", qstats={"mean": torch.ones(2, 16)})
    assert plain.split == keyed.split == "keys" and plain.qdigest is None and keyed.qdigest is None
    for a, b in zip(plain.levels, keyed.levels):
        assert torch.equal(a.mean_k, b.mean_k) and torch.equal(a.count, b.count) and torch.equal(a.radius, b.radius)
        assert (a.tok is None and b.tok is None) or torch.equal(a.tok, b.tok)


def test_qmean_leaves_are_sorted_slabs_of_the_mean_logit():
    h, n, d = 2, 300, 16
    k, v = _kv(h, n, d, seed=2)
    qbar = torch.randn(h, d, generator=torch.Generator().manual_seed(3))
    tree = build_tree(k, v, leaf=8, fanout=4, split="qmean", qstats={"mean": qbar, "digest": "d1"})
    assert tree.split == "qmean" and tree.qdigest == "d1" and tree.stats["split"] == "qmean"
    for head in range(h):
        unit = qbar[head] / qbar[head].norm()
        logits = k[head] @ unit
        leaves = _leaves(tree, head)
        assert sorted(t for leaf in leaves for t in leaf) == list(range(n))  # every token in exactly one leaf
        for lo, hi in zip(leaves[:-1], leaves[1:]):  # consecutive leaves are slabs: the lower one is not above the next
            assert logits[lo].max() <= logits[hi].min() + 1e-5


def test_qcov_with_the_identity_metric_is_the_key_split():
    h, n, d = 2, 300, 16
    k, v = _kv(h, n, d, seed=4)
    eye = torch.eye(d).expand(h, d, d).clone()
    keyed = build_tree(k, v, leaf=8, fanout=4)
    qcov = build_tree(k, v, leaf=8, fanout=4, split="qcov", qstats={"second": eye, "digest": "eye"})
    assert qcov.split == "qcov" and qcov.qdigest == "eye"
    for a, b in zip(keyed.levels, qcov.levels):
        assert torch.equal(a.mean_k, b.mean_k) and torch.equal(a.count, b.count)
        assert (a.tok is None and b.tok is None) or torch.equal(a.tok, b.tok)


def test_qcov_reduces_the_query_averaged_within_leaf_variance_when_queries_see_a_low_variance_key_direction():
    # keys spread widely along e0, little along e1; the queries only see e1. The key split follows e0, so a leaf still
    # spreads along e1 (the query direction); the query-metric split follows e1 and its leaves are narrow where q looks.
    h, n, d = 1, 512, 4
    g = torch.Generator().manual_seed(5)
    z = torch.randn(h, n, d, generator=g)
    k = z * torch.tensor([10.0, 1.0, 0.1, 0.1])
    v = torch.randn(h, n, d, generator=g)
    q = torch.randn(h, 2000, d, generator=g) * torch.tensor([0.01, 1.0, 0.0, 0.0])
    m = (torch.einsum("hcd,hce->hde", q.double(), q.double()) / q.shape[1]).float()
    keyed = build_tree(k, v, leaf=16, fanout=4)
    qcov = build_tree(k, v, leaf=16, fanout=4, split="qcov", qstats={"second": m})
    before = _within_query_variance(keyed, k, m)
    after = _within_query_variance(qcov, k, m)
    assert after < 0.2 * before, (before, after)


def test_a_non_positive_semidefinite_metric_is_clamped_and_gives_a_valid_tree():
    h, n, d = 1, 200, 8
    k, v = _kv(h, n, d, seed=6)
    m = torch.diag(torch.tensor([1.0, -1e-7, 0.5, 0.5, 2.0, 0.1, 0.1, 0.1])).expand(h, d, d).clone()
    tree = build_tree(k, v, leaf=8, fanout=4, split="qcov", qstats={"second": m})
    assert torch.isfinite(tree.levels[0].mean_k).all() and torch.isfinite(tree.levels[-1].radius).all()
    assert sorted(t for leaf in _leaves(tree) for t in leaf) == list(range(n))


def test_query_splits_refuse_missing_or_wrong_statistics():
    h, n, d = 2, 64, 8
    k, v = _kv(h, n, d, seed=7)
    with pytest.raises(ValueError, match="needs query statistics"):
        build_tree(k, v, leaf=8, fanout=4, split="qmean")
    with pytest.raises(ValueError, match="needs query statistics"):
        build_tree(k, v, leaf=8, fanout=4, split="qcov", qstats={"mean": torch.ones(h, d)})
    with pytest.raises(ValueError, match="shape"):
        build_tree(k, v, leaf=8, fanout=4, split="qmean", qstats={"mean": torch.ones(h + 1, d)})
    with pytest.raises(ValueError, match="shape"):
        build_tree(k, v, leaf=8, fanout=4, split="qcov", qstats={"second": torch.eye(d)})
    with pytest.raises(ValueError, match="split must be one of"):
        build_tree(k, v, leaf=8, fanout=4, split="norm")


def test_load_qstats_reads_a_file_and_names_it_by_digest(tmp_path):
    h, d = 2, 8
    layers = {0: {"mean": torch.ones(h, d, dtype=torch.float64), "second": _moment(h, d).double(), "rows": 400}}
    path = tmp_path / "qstats.pt"
    torch.save({"layers": layers, "ckpt": None, "windows": ["train_x.jsonl"], "n_questions": 3}, path)
    qs = load_qstats(path)
    assert len(qs["digest"]) == 12 and qs["path"] == str(path)
    entry = layer_qstats(qs, 0)
    assert set(entry) == {"mean", "second", "digest"} and entry["digest"] == qs["digest"]
    with pytest.raises(ValueError, match="no layer 3"):
        layer_qstats(qs, 3)
    torch.save({"layers": {}}, tmp_path / "empty.pt")
    with pytest.raises(ValueError, match="no query statistics"):
        load_qstats(tmp_path / "empty.pt")
