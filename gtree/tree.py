"""Balanced centroid trees over cached keys: build, query splits, leaf layout and storage (gtree.tree).

Build (once per context window and layer; keys and values are constants, so nothing here carries gradient). The keys of
one KV head are split recursively in halves along their principal direction: a few power iterations per segment give
the direction, a sort of the projections puts the lower half first. Splitting stops at leaves of `leaf` slots. Leaves
are then grouped `fanout` at a time into the next level, and so on, until a level has at most `fanout` nodes; those
are the children of the root. Every split is a sort of a contiguous segment, so the nodes of a level are contiguous
blocks of one token order, and the children of node j are nodes j * fanout ... j * fanout + fanout - 1 of the level
below. Slots past the end of the context are padding (count 0, token -1). A node stores the count of real tokens, the
mean key, the mean value and a radius (the largest distance of a member key from the mean; above the leaves it is an
upper bound from the children).

Splits (build_tree, `split`). "keys" is the split above: the principal direction of the centred keys of a segment. "qmean"
sorts every segment by k . qbar, qbar the unit mean query of the KV head: no power iterations, and the leaves are slabs of
the mean logit. "qcov" splits along the principal direction of the keys in the query metric: with M the second moment
E[q q^T] of the queries of the KV head (qstats["second"]) and T = M^{1/2}, the keys are whitened to x T (the queries become
isotropic), the power iterations find the principal direction u of the centred whitened keys, and the segment is sorted by
(k - mu) . T u. So the leaves follow the logit spread that the queries see, and M = I gives the key split. qmean and qcov
need the query statistics of the layer (scripts/collect_qstats.py, load_qstats); without them, or with statistics of the
wrong shape, build_tree raises ValueError. A tree records its split and the digest of its statistics (GTree.split,
GTree.qdigest), which the context cache keys on.

Summary statistics (build_tree, `var` and `vcorr_rank`; gtree.attend reads them when its GTreeOpts ask). With var, every
node stores var_k [H, M, D], the per-dimension variance of its member keys, aggregated exactly from its children
(var_p = sum_c w_c (var_c + dk_c^2), w_c = n_c / n_p, dk_c = mu_c - mu_p). With vcorr_rank r > 0, the value-key
cross-covariance C = E[(v - vbar)(k - mu)^T] of every node is aggregated exactly (C_p = sum_c w_c (C_c + dv_c dk_c^T),
dv_c = vbar_c - vbar_p), one level at a time, and compressed by a randomised low-rank SVD to the factors P [Dv, r] and
W [D, r] with C ~ P W^T; the value radius vradius (the largest |v - vbar| of the members, aggregated like the key radius)
bounds the correction. The levels below vcorr_min_level keep none of the correction arrays.

Shapes. Per KV head: keys [H, N, D], values [H, N, Dv], queries [H, C, D] (C rows per head; GQA callers fold the query
heads of a group into the rows). Trees are per (layer, KV head): one tree holds all KV heads of its layer."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass, field, replace
from functools import wraps
from pathlib import Path

import torch
import torch.nn.functional as F

SDPA_ALIGN = 64
"""The keys of the sdpa form are padded with masked columns to a multiple of this (the memory-efficient kernel reads
the mask in aligned blocks; the padding columns hold zeros and carry -inf)."""
SPLITS = ("keys", "qmean", "qcov")
"""The splits of build_tree (see the module docstring)."""
SVD_OVERSAMPLE = 4
"""build_tree's value correction: the range finder of a node's cross-covariance sketches rank + SVD_OVERSAMPLE columns."""
SVD_ITERS = 4
"""build_tree's value correction: the power iterations of the range finder (a QR after each product)."""
PROBE_ALIGN = 8
"""The value dimension of the sdpa probe form (the value correction) is padded to a multiple of this: the memory-efficient
kernel takes aligned value rows."""


@dataclass
class GTreeLevel:
    """One level of a tree (bottom-up index: level 0 holds the leaves). Node arrays are per KV head. The statistics are
    optional: var_k with build_tree's var; vc_p, vc_w and vradius with its vcorr_rank (see the module docstring)."""

    mean_k: torch.Tensor  # [H, M, D] float32: mean of the member keys (zero for an empty node)
    mean_v: torch.Tensor  # [H, M, Dv] float32: mean of the member values
    count: torch.Tensor  # [H, M] int64: real tokens under the node
    radius: torch.Tensor  # [H, M] float32: largest distance of a member key from mean_k (an upper bound above leaves)
    tok: torch.Tensor | None = None  # [H, M, leaf] int64: token ids of the leaf slots, -1 for padding (leaves only)
    var_k: torch.Tensor | None = None  # [H, M, D] float32: per-dimension variance of the member keys (E[(k - mu)^2])
    vc_p: torch.Tensor | None = None  # [H, M, Dv, R] float32: left factor P = U S of C ~ P W^T (the top R singular triplets)
    vc_w: torch.Tensor | None = None  # [H, M, D, R] float32: right factor W = V of C ~ P W^T
    vradius: torch.Tensor | None = None  # [H, M] float32: largest |v - vbar| of a member (an upper bound above leaves)


@dataclass
class GTree:
    """A balanced centroid tree over the keys and values of one layer. levels[0] are the leaves; levels[-1] is the top
    level (at most `fanout` nodes, the children of the root). keys and values are references to the cached tensors (not
    copies), in their own dtype. Levels below the top are padded to a multiple of fanout (their padding has count 0)."""

    levels: list[GTreeLevel]
    keys: torch.Tensor
    values: torch.Tensor
    leaf: int
    fanout: int
    build_s: float = 0.0
    stats: dict = field(default_factory=dict)
    sdpa: dict = field(default_factory=dict, repr=False)
    """The constants of the sdpa implementation, one _SdpaConsts per key dtype (built on first use, see _sdpa_consts)."""
    order: torch.Tensor | None = field(default=None, repr=False)
    """Leaf layout only (to_leaf_layout): [H, N] long, the token of every key row. The keys and values are then stored in
    this order, and the tree's leaf slots hold row numbers. None: the rows of keys and values are the tokens."""
    split: str = "keys"
    """The split the tree was built with (build_tree: "keys", "qmean" or "qcov")."""
    qdigest: str | None = None
    """The digest of the query statistics the split used (load_qstats); None for the key split."""
    vc_gram: dict = field(default_factory=dict, repr=False)
    """The Gram matrices P^T P of the value-correction factors, per (level, rank), cached by gtree.attend on first use."""

    @property
    def depth(self) -> int:
        return len(self.levels)

    @property
    def n_tokens(self) -> int:
        return int(self.keys.shape[1])

    @property
    def n_kv(self) -> int:
        return int(self.keys.shape[0])

    def full_beams(self) -> tuple[int, ...]:
        """The beams that keep every node: the top level in full, then every child of a kept node."""
        out = [self.levels[-1].count.shape[1]]
        for _ in range(self.depth - 1):
            out.append(out[-1] * self.fanout)
        return tuple(out)

    def candidates(self, beams: tuple[int, ...]) -> list[int]:
        """Candidates scored at each level for the given beams (the top level: all of its nodes)."""
        out = [self.levels[-1].count.shape[1]]
        for b in beams[:-1]:
            out.append(b * self.fanout)
        return out


def _pad_level(lv: GTreeLevel, multiple: int) -> GTreeLevel:
    """The level with its node arrays padded (count 0, token -1, statistics 0) to a multiple of `multiple` nodes."""
    m = lv.count.shape[1]
    target = -(-m // multiple) * multiple
    if target == m:
        return lv
    extra = target - m

    def pad(t: torch.Tensor, fill=0):
        block = t.new_full((t.shape[0], extra) + tuple(t.shape[2:]), fill)
        return torch.cat([t, block], dim=1)

    def opt(t: torch.Tensor | None, fill=0):
        return None if t is None else pad(t, fill)

    return GTreeLevel(mean_k=pad(lv.mean_k), mean_v=pad(lv.mean_v), count=pad(lv.count), radius=pad(lv.radius),
                      tok=opt(lv.tok, -1), var_k=opt(lv.var_k), vc_p=opt(lv.vc_p), vc_w=opt(lv.vc_w),
                      vradius=opt(lv.vradius))


def _aggregate(child: GTreeLevel, fanout: int) -> GTreeLevel:
    """The parent level of a child level whose node count is a multiple of fanout: count-weighted means and the
    radius bound max over the children of |mean_child - mean_parent| + radius_child. With var_k, the variance of the
    union: the count-weighted children's variances plus their squared mean offsets."""
    h, m, d = child.mean_k.shape
    mp = m // fanout
    cnt = child.count.view(h, mp, fanout)
    tot = cnt.sum(-1)
    denom = tot.clamp_min(1).to(child.mean_k.dtype)[..., None]
    mean_k = (child.mean_k * child.count[..., None].to(child.mean_k.dtype)).view(h, mp, fanout, d).sum(2) / denom
    dv = child.mean_v.shape[-1]
    mean_v = (child.mean_v * child.count[..., None].to(child.mean_v.dtype)).view(h, mp, fanout, dv).sum(2) / denom
    dist = (child.mean_k.view(h, mp, fanout, d) - mean_k[:, :, None]).norm(dim=-1)
    reach = torch.where(cnt > 0, dist + child.radius.view(h, mp, fanout), torch.zeros_like(dist))
    var_k = None
    if child.var_k is not None:
        dk = child.mean_k.view(h, mp, fanout, d) - mean_k[:, :, None]
        wgt = cnt.to(denom.dtype)[..., None] / denom[..., None]  # [H, Mp, F, 1]: n_c / n_p
        var_k = ((child.var_k.view(h, mp, fanout, d) + dk * dk) * wgt).sum(2)
    return GTreeLevel(mean_k=mean_k, mean_v=mean_v, count=tot, radius=reach.amax(-1), var_k=var_k)


def _pad_cov(cov: tuple, m: int) -> tuple:
    """The value-key covariance and value radius of a level (cov = (C [H, M, Dv, D], rho [H, M])) padded with empty nodes
    to m nodes."""
    c, rho = cov
    extra = m - c.shape[1]
    if extra == 0:
        return cov
    return (torch.cat([c, c.new_zeros((c.shape[0], extra) + tuple(c.shape[2:]))], dim=1),
            torch.cat([rho, rho.new_zeros((rho.shape[0], extra))], dim=1))


def _aggregate_cov(child: GTreeLevel, cov: tuple, parent: GTreeLevel, fanout: int) -> tuple:
    """The value-key cross-covariance C [H, Mp, Dv, D] and the value radius [H, Mp] of the parent level, from the children's
    (cov, the children padded to a multiple of fanout): exact. C_p = sum_c w_c (C_c + dv_c dk_c^T) with w_c = n_c / n_p,
    dv_c = vbar_c - vbar_p and dk_c = mu_c - mu_p (the cross terms vanish: the children's offsets have zero mean); rho_p is
    the max over the non-empty children of |dv_c| + rho_c. One child at a time, so only the children's and the parent's
    arrays are alive."""
    c, rho = cov
    h, m, dv, d = c.shape
    mp = m // fanout
    cnt = child.count.view(h, mp, fanout)
    denom = parent.count.clamp_min(1).to(c.dtype)[..., None]
    wgt = cnt.to(c.dtype) / denom  # [H, Mp, F]
    dk = child.mean_k.view(h, mp, fanout, d) - parent.mean_k[:, :, None]
    dvm = child.mean_v.view(h, mp, fanout, dv) - parent.mean_v[:, :, None]
    cv = c.reshape(h, mp, fanout, dv, d)
    out = torch.zeros(h, mp, dv, d, dtype=c.dtype, device=c.device)
    for i in range(fanout):
        out += wgt[:, :, i, None, None] * (cv[:, :, i] + torch.einsum("hmv,hmd->hmvd", dvm[:, :, i], dk[:, :, i]))
    dist = dvm.norm(dim=-1)
    reach = torch.where(cnt > 0, dist + rho.view(h, mp, fanout), torch.zeros_like(dist))
    return out, reach.amax(-1)


def _low_rank(c: torch.Tensor, rank: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """The rank factors of every matrix of c [H, M, Dv, D] (float32): P [H, M, Dv, r] = U S and W [H, M, D, r] = V, with
    c ~ P W^T on the top r singular triplets. A randomised range finder (a Gaussian sketch of rank + SVD_OVERSAMPLE columns,
    SVD_ITERS power iterations with a QR after each product) and an exact SVD of the small projected matrix. The singular
    values come out sorted, so the first r' columns of the factors are the rank-r' factors. Exact at rank min(Dv, D): the
    sketch then spans the range of every matrix."""
    h, m, dv, d = c.shape
    q = min(rank + SVD_OVERSAMPLE, dv, d)
    omega = torch.randn(h, m, d, q, generator=gen).to(c.device)
    y = torch.linalg.qr(c @ omega).Q
    for _ in range(SVD_ITERS):
        z = torch.linalg.qr(c.transpose(-1, -2) @ y).Q
        y = torch.linalg.qr(c @ z).Q
    ub, s, vh = torch.linalg.svd(y.transpose(-1, -2) @ c, full_matrices=False)
    p = (y @ ub[..., :rank]) * s[..., None, :rank]
    w = vh[..., :rank, :].transpose(-1, -2)
    return p.contiguous(), w.contiguous()


def _attach_cov(lv: GTreeLevel, cov: tuple, j: int, rank: int, min_level: int, seed: int) -> GTreeLevel:
    """The level with its value-correction arrays (vc_p, vc_w, vradius) when its index j (bottom-up) reaches min_level, else
    the level itself. The full covariance is compressed to rank by _low_rank; the caller drops it. The sketch of level j
    is drawn from its own seed (seed + 1 + j), so a level's factors do not depend on the other levels or on min_level."""
    if j < min_level:
        return lv
    c, rho = cov
    p, w = _low_rank(c, rank, torch.Generator().manual_seed(seed + 1 + j))
    return replace(lv, vc_p=p, vc_w=w, vradius=rho)


def no_autocast(fn):
    """Runs fn with autocast off on the device of its first tensor argument: the clustering and the traversal are float32
    by design, and under fp16 autocast their matmuls would return half precision."""

    @wraps(fn)
    def wrapped(x, *args, **kwargs):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return fn(x, *args, **kwargs)

    return wrapped


def _normalise(u: torch.Tensor) -> torch.Tensor:
    return u / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _split_inputs(split: str, qstats, h: int, d: int, dev) -> torch.Tensor | None:
    """The per-head input of a query split: the unit mean query qbar [H, D] ("qmean") or T = M^{1/2} [H, D, D] ("qcov", M
    the query second moment), on dev. None for the key split. M is symmetrised and decomposed in float64 on the CPU, and
    its tiny negative eigenvalues are clamped to zero. Raises ValueError for an unknown split, or for statistics that are
    missing or of the wrong shape."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "keys":
        return None
    name, want = ("mean", (h, d)) if split == "qmean" else ("second", (h, d, d))
    t = qstats.get(name) if isinstance(qstats, dict) else None
    if t is None:
        raise ValueError(f"split {split!r} needs query statistics qstats[{name!r}] of shape {want} "
                         f"(scripts/collect_qstats.py writes them)")
    t = torch.as_tensor(t).detach().double().cpu()
    if tuple(t.shape) != want:
        raise ValueError(f"split {split!r} needs qstats[{name!r}] of shape {want}, got {tuple(t.shape)}")
    if split == "qmean":
        return _normalise(t).float().to(dev)
    m = 0.5 * (t + t.transpose(-1, -2))
    evals, evecs = torch.linalg.eigh(m)
    root = evecs * evals.clamp_min(0.0).sqrt()[..., None, :]  # V diag(sqrt(max(eig, 0))): the square root of M
    return (root @ evecs.transpose(-1, -2)).float().to(dev)


@no_autocast
@torch.no_grad()
def build_tree(keys: torch.Tensor, values: torch.Tensor, leaf: int = 64, fanout: int = 16, iters: int = 6,
               seed: int = 0, split: str = "keys", qstats: dict | None = None, var: bool = False, vcorr_rank: int = 0,
               vcorr_min_level: int = 1) -> GTree:
    """The balanced centroid tree of keys [H, N, D] and values [H, N, Dv] (see the module docstring). Deterministic for a
    given seed. The clustering uses float32 on the device of keys. iters: power iterations per split. split: "keys", "qmean"
    or "qcov". qstats: the query statistics of the layer, a dict with "mean" [H, D] (qmean), "second" [H, D, D] (qcov) and
    optionally "digest" (load_qstats); ignored by the key split. var: the per-dimension key variance of every node (var_k).
    vcorr_rank r > 0: the value-key cross-covariance of every node as rank-r factors (vc_p, vc_w, and the value radius
    vradius), at the levels from vcorr_min_level up (0: the leaves too; a higher level keeps none). A tree built with rank R
    serves every rank r <= R by the first r columns of its factors (the singular values are sorted). With the defaults the
    tree is the one of the earlier builds. Raises ValueError for a bad split, bad statistics, or a rank above min(D, Dv)."""
    import time

    if leaf < 1 or fanout < 2:
        raise ValueError(f"leaf must be at least 1 and fanout at least 2, got leaf={leaf} fanout={fanout}")
    if keys.dim() != 3 or values.shape[:2] != keys.shape[:2]:
        raise ValueError("keys [H, N, D] and values [H, N, Dv] must agree on H and N")
    if vcorr_rank < 0 or vcorr_min_level < 0:
        raise ValueError(f"vcorr_rank and vcorr_min_level must be at least 0, got {vcorr_rank} and {vcorr_min_level}")
    t0 = time.perf_counter()
    k, v = keys.detach(), values.detach()
    h, n, d = k.shape
    if n < 1:
        raise ValueError("the context is empty")
    dv = v.shape[-1]
    if vcorr_rank > min(d, dv):
        raise ValueError(f"vcorr_rank {vcorr_rank} exceeds min(D, Dv) = {min(d, dv)}")
    dev = k.device
    metric = _split_inputs(split, qstats, h, d, dev)
    qdigest = qstats.get("digest") if split != "keys" and isinstance(qstats, dict) else None
    n_leaves = -(-n // leaf)
    p2 = 1 << (n_leaves - 1).bit_length()  # leaves of a power-of-two count: every split halves a full segment
    total = p2 * leaf
    x = torch.zeros(h, total, d, device=dev, dtype=torch.float32)
    x[:, :n] = k.float()
    valid = torch.zeros(h, total, dtype=torch.bool, device=dev)
    valid[:, :n] = True
    perm = torch.arange(total, device=dev).expand(h, total).clone()  # the token each slot holds (>= n: padding)
    gen = torch.Generator().manual_seed(seed)  # on the CPU, so every device gets the same directions
    seg = total
    while seg > leaf:
        g = total // seg
        xs = x.view(h, g, seg, d)
        vs = valid.view(h, g, seg).float()
        if split == "qmean":  # the slabs of the mean logit: a sort along qbar, no power iterations
            proj = (xs @ metric[:, None, :, None]).squeeze(-1).masked_fill(vs == 0, float("inf"))
        else:
            cnt = vs.sum(-1, keepdim=True).clamp_min(1.0)
            mu = (xs * vs[..., None]).sum(2, keepdim=True) / cnt[..., None]
            xc = (xs - mu) * vs[..., None]
            # qcov works on the whitened keys xc T: the power iterations and the projection are then those of the key
            # split (with T = I they are the same operations on the same numbers)
            xt = xc if metric is None else xc @ metric[:, None]
            u = _normalise(torch.randn(h, g, d, generator=gen).to(dev))
            for _ in range(iters):
                proj = (xt @ u[..., None]).squeeze(-1)
                u = _normalise((xt.transpose(-1, -2) @ proj[..., None]).squeeze(-1))
            proj = (xt @ u[..., None]).squeeze(-1).masked_fill(vs == 0, float("inf"))
        order = proj.argsort(dim=-1)
        x = xs.gather(2, order[..., None].expand(-1, -1, -1, d)).reshape(h, total, d)
        valid = valid.view(h, g, seg).gather(2, order).reshape(h, total)
        perm = perm.view(h, g, seg).gather(2, order).reshape(h, total)
        seg //= 2

    xl = x.view(h, p2, leaf, d)
    vmask = valid.view(h, p2, leaf)
    tok = torch.where(valid, perm, torch.full_like(perm, -1)).view(h, p2, leaf)
    count = vmask.sum(-1)
    denom = count.clamp_min(1).float()[..., None]
    mean_k = xl.sum(2) / denom
    vals = v.float().gather(1, perm.clamp(max=n - 1)[..., None].expand(-1, -1, dv)) * valid[..., None]
    mean_v = vals.view(h, p2, leaf, dv).sum(2) / denom
    radius = ((xl - mean_k[:, :, None]).norm(dim=-1) * vmask).amax(-1)
    var_k = None
    if var:  # the leaves' key variances, from their members
        var_k = ((xl - mean_k[:, :, None]).square() * vmask[..., None]).sum(2) / denom
    cov = None
    if vcorr_rank:  # the leaves' value-key cross-covariance C = E[(v - vbar)(k - mu)^T] and value radius, from their members
        dk = (xl - mean_k[:, :, None]) * vmask[..., None]
        dvm = (vals.view(h, p2, leaf, dv) - mean_v[:, :, None]) * vmask[..., None]
        cov = (torch.einsum("hplv,hpld->hpvd", dvm, dk) / denom[..., None], dvm.norm(dim=-1).amax(-1))
    levels = [GTreeLevel(mean_k=mean_k, mean_v=mean_v, count=count, radius=radius, tok=tok, var_k=var_k)]
    while levels[-1].count.shape[1] > fanout:
        child = _pad_level(levels[-1], fanout)
        j = len(levels) - 1
        parent = _aggregate(child, fanout)
        if cov is not None:  # the full covariance of this level is compressed here, the parent's is kept for the next
            cov = _pad_cov(cov, child.count.shape[1])
            parent_cov = _aggregate_cov(child, cov, parent, fanout)
            child = _attach_cov(child, cov, j, vcorr_rank, vcorr_min_level, seed)
            cov = parent_cov
        levels[-1] = child
        levels.append(parent)
    if cov is not None:
        levels[-1] = _attach_cov(levels[-1], cov, len(levels) - 1, vcorr_rank, vcorr_min_level, seed)
    tree = GTree(levels=levels, keys=keys, values=values, leaf=leaf, fanout=fanout, build_s=time.perf_counter() - t0,
                 split=split, qdigest=qdigest)
    tree.stats = {"leaves": int((count > 0).sum(-1).float().mean()), "slots": p2, "fill": n / (p2 * leaf),
                  "nodes_per_level": [int(lv.count.shape[1]) for lv in levels], "split": split}
    return tree


def load_qstats(path) -> dict:
    """The query statistics written by scripts/collect_qstats.py: {"layers": {layer: {"mean": [H, D], "second": [H, D, D],
    "rows": int}}, ...}, with "path" and "digest" added (12 hex digits of the sha1 of the file: the name of the statistics
    in the context cache). Raises ValueError when the file holds no layers."""
    path = Path(path)
    data = path.read_bytes()
    obj = torch.load(io.BytesIO(data), map_location="cpu")
    if not isinstance(obj, dict) or not isinstance(obj.get("layers"), dict) or not obj["layers"]:
        raise ValueError(f"{path} holds no query statistics (no layers): write it with scripts/collect_qstats.py")
    return {**obj, "path": str(path), "digest": hashlib.sha1(data).hexdigest()[:12]}


def layer_qstats(qstats: dict, layer: int) -> dict:
    """The statistics of one layer of load_qstats's dict, as build_tree takes them: {"mean", "second", "digest"}. Raises
    ValueError when the file has no entry for the layer."""
    entry = qstats["layers"].get(layer)
    if entry is None:
        raise ValueError(f"the query statistics of {qstats.get('path', '?')} have no layer {layer}")
    return {"mean": entry["mean"], "second": entry["second"], "digest": qstats["digest"]}


def leaf_cosine(tree: GTree, n_pairs: int = 4096, seed: int = 0) -> dict:
    """Clustering quality on the real keys of the first KV head. Pairs of keys that share a leaf (two members drawn from a
    random leaf with at least two tokens) against random pairs of keys: the mean cosine of each. "raw" uses the keys as
    they are; "centred" subtracts the mean key of the context first, since real keys share a large common direction that
    makes raw cosines close to 1 whatever the grouping."""
    gen = torch.Generator().manual_seed(seed)
    keys = tree.keys[0].float().cpu()
    tok = tree.levels[0].tok[0].cpu()
    occupied = (tok >= 0).sum(-1)
    leaves = torch.nonzero(occupied >= 2).squeeze(-1)
    if leaves.numel() == 0:
        return {"within": float("nan"), "random": float("nan"), "within_centred": float("nan"),
                "random_centred": float("nan"), "pairs": 0}
    pick = leaves[torch.randint(0, leaves.numel(), (n_pairs,), generator=gen)]
    a_idx = torch.empty(n_pairs, dtype=torch.long)
    b_idx = torch.empty(n_pairs, dtype=torch.long)
    for i, leaf_id in enumerate(pick.tolist()):
        members = tok[leaf_id][tok[leaf_id] >= 0]
        j, l_ = torch.randperm(members.numel(), generator=gen)[:2].tolist()
        a_idx[i], b_idx[i] = members[j], members[l_]
    r_a = torch.randint(0, keys.shape[0], (n_pairs,), generator=gen)
    r_b = torch.randint(0, keys.shape[0], (n_pairs,), generator=gen)

    def mean_cos(x, a, b):
        xn = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        return float((xn[a] * xn[b]).sum(-1).mean())

    centred = keys - keys.mean(0, keepdim=True)
    return {"within": mean_cos(keys, a_idx, b_idx), "random": mean_cos(keys, r_a, r_b),
            "within_centred": mean_cos(centred, a_idx, b_idx), "random_centred": mean_cos(centred, r_a, r_b),
            "pairs": n_pairs}


# ------------------------------------------------------------------------------------------------------ the sdpa form


@dataclass(frozen=True)
class _SdpaConsts:
    """The constants of the sdpa form of one tree and key dtype. keys [H, S, D] and values [H, S, Dv]: rows [0, n_tok) are
    the tokens in the tree's leaf order (the real tokens of leaf l are the rows l * leaf onwards, up to its end), the next
    m rows the node means of all levels, top first, and the rest zeros (masked columns; S a multiple of SDPA_ALIGN). pad
    [H, 1, L, leaf]: 0 on the leaf slots that hold a token and -inf on the padding slots, in the keys' dtype. logc [H, M]
    float32: log(count) of every node, in the same order. n_tok: the tokens of the context. n_pad = L * leaf >= n_tok: the
    leaf slots, whose first n_tok columns are the token block of the mask. m: the nodes."""

    keys: torch.Tensor
    values: torch.Tensor
    pad: torch.Tensor
    logc: torch.Tensor
    n_tok: int
    n_pad: int
    m: int


def _leaf_order(tok: torch.Tensor, n: int) -> torch.Tensor:
    """[H, n] long: the token of every row in leaf order, from the leaf slots tok [H, L, leaf] (-1 on padding).
    build_tree puts the n real tokens in the first n slots (checked here), so the leaf order is the slot order."""
    flat = tok.reshape(tok.shape[0], -1)
    if not bool((flat[:, :n] >= 0).all()) or bool((flat[:, n:] >= 0).any()):
        raise RuntimeError("the real tokens of a tree are not its first n leaf slots")
    return flat[:, :n].clone()


def _logc(levels: list) -> torch.Tensor:
    """[H, M] float32: log(count) of every node of the levels (given top first)."""
    return torch.cat([torch.log(lv.count.clamp_min(1).float()) for lv in levels], dim=1)


def _build_sdpa_consts(tree: GTree, dtype: torch.dtype) -> _SdpaConsts:
    """The sdpa constants of the tree in dtype (not kept on the tree: _sdpa_consts does that). A token-order tree is gathered
    into leaf order here; a tree in leaf layout (order set) already holds its rows in leaf order."""
    tok = tree.levels[0].tok  # [H, L, leaf]
    h, n_leaves, leaf = tok.shape
    n = tree.n_tokens
    n_pad = n_leaves * leaf
    levels = list(reversed(tree.levels))  # top first
    m = sum(lv.count.shape[1] for lv in levels)
    width = -(-(n + m) // SDPA_ALIGN) * SDPA_ALIGN
    keys, values = tree.keys.detach(), tree.values.detach()
    if tree.order is None:
        index = _leaf_order(tok, n)[..., None]
        keys = keys.gather(1, index.expand(-1, -1, keys.shape[-1]))
        values = values.gather(1, index.expand(-1, -1, values.shape[-1]))
    k_all = torch.zeros(h, width, keys.shape[-1], dtype=dtype, device=tok.device)
    v_all = torch.zeros(h, width, values.shape[-1], dtype=dtype, device=tok.device)
    k_all[:, :n] = keys.to(dtype)
    v_all[:, :n] = values.to(dtype)
    k_all[:, n: n + m] = torch.cat([lv.mean_k for lv in levels], dim=1).to(dtype)
    v_all[:, n: n + m] = torch.cat([lv.mean_v for lv in levels], dim=1).to(dtype)
    pad = torch.where(tok < 0, float("-inf"), 0.0).to(dtype)[:, None]
    return _SdpaConsts(keys=k_all, values=v_all, pad=pad, logc=_logc(levels), n_tok=n, n_pad=n_pad, m=m)


def _sdpa_consts(tree: GTree, dtype: torch.dtype) -> _SdpaConsts:
    """The sdpa constants of the tree in dtype: built once per tree and dtype, kept on the tree (GTree.sdpa). Detached,
    so no gradient reaches the keys or values."""
    hit = tree.sdpa.get(dtype)
    if hit is None:
        hit = _build_sdpa_consts(tree, dtype)
        tree.sdpa[dtype] = hit
    return hit


def _sdpa_probe(tree: GTree, base: _SdpaConsts) -> _SdpaConsts:
    """The sdpa constants of the tree with one probe column, for the value correction (gtree.attend._sdpa_chunk): a key row
    of zeros after the tokens and the node means (the base's padding row when it has one, else one more row), and values
    with one more column, padded to a multiple of PROBE_ALIGN, that is 1 on the probe row and 0 elsewhere. The output's
    column Dv is then the probe's share of the softmax. Built once per tree and dtype (under the key ("probe", dtype) in
    GTree.sdpa) and detached; the keys are the base's own when the padding has room, so only the values are copied."""
    key = ("probe", base.keys.dtype)
    hit = tree.sdpa.get(key)
    if hit is None:
        width = base.keys.shape[1]
        dv = base.values.shape[-1]
        used = base.n_tok + base.m
        need = -(-(used + 1) // SDPA_ALIGN) * SDPA_ALIGN
        keys = base.keys if need == width else F.pad(base.keys, (0, 0, 0, need - width))
        values = F.pad(base.values, (0, -(-(dv + 1) // PROBE_ALIGN) * PROBE_ALIGN - dv, 0, need - width))
        values[:, used, dv] = 1
        hit = _SdpaConsts(keys=keys, values=values, pad=base.pad, logc=base.logc, n_tok=base.n_tok, n_pad=base.n_pad,
                          m=base.m)
        tree.sdpa[key] = hit
    return hit


def leaf_tree_from_store(levels: list, store_k: torch.Tensor, store_v: torch.Tensor, *, n: int, leaf: int, fanout: int,
                         order: torch.Tensor, stats: dict | None = None, split: str = "keys",
                         qdigest: str | None = None) -> GTree:
    """A tree in leaf layout over its stored sdpa arrays: store_k [H, W, D] and store_v [H, W, Dv] (rows [0, n) the tokens
    in leaf order, then the node means of all levels top first, then zeros: the layout of _build_sdpa_consts), levels (the
    leaf level's tok holds row numbers) and order [H, n] (the token of every row). The tree's keys and values are the first
    n rows of the stores, and its sdpa constants are the stores themselves, so nothing is copied. Raises ValueError when
    the shapes do not match n and the node counts."""
    tok = levels[0].tok
    m = sum(lv.count.shape[1] for lv in levels)
    width = -(-(n + m) // SDPA_ALIGN) * SDPA_ALIGN
    if tuple(store_k.shape) != (tok.shape[0], width, store_k.shape[-1]) or \
            tuple(store_v.shape[:2]) != tuple(store_k.shape[:2]):
        raise ValueError(f"sdpa store of shape {tuple(store_k.shape)} does not fit {n} tokens and {m} nodes")
    if tuple(order.shape) != (tok.shape[0], n):
        raise ValueError(f"order of shape {tuple(order.shape)} is not [{tok.shape[0]}, {n}]")
    for j, lv in enumerate(levels):  # the summary statistics (var_k, vc_p, vc_w, vradius) fit their nodes
        for name, t in (("var_k", lv.var_k), ("vc_p", lv.vc_p), ("vc_w", lv.vc_w), ("vradius", lv.vradius)):
            if t is not None and (t.shape[0] != tok.shape[0] or t.shape[1] != lv.count.shape[1]):
                raise ValueError(f"level {j}: {name} of shape {tuple(t.shape)} does not fit {lv.count.shape[1]} nodes")
    n_pad = tok.shape[1] * tok.shape[2]
    dtype = store_k.dtype
    pad = torch.where(tok < 0, float("-inf"), 0.0).to(dtype)[:, None]
    consts = _SdpaConsts(keys=store_k, values=store_v, pad=pad, logc=_logc(list(reversed(levels))), n_tok=n,
                         n_pad=n_pad, m=m)
    return GTree(levels=levels, keys=store_k[:, :n], values=store_v[:, :n], leaf=leaf, fanout=fanout,
                 stats=dict(stats or {}), sdpa={dtype: consts}, order=order, split=split, qdigest=qdigest)


def to_leaf_layout(tree: GTree) -> GTree:
    """The tree in leaf layout (the layout of a context cache that keeps one copy of its keys and values, see the module
    docstring). The rows of keys and values are rewritten in leaf order (the sdpa constants of the tree's key dtype are
    built once, and they become the stores), the leaf slots hold row numbers, and the node statistics are unchanged, so the
    beam search of the new tree selects the same leaves. The token-order tree is not kept."""
    if tree.order is not None:
        raise ValueError("the tree is in leaf layout already")
    dtype = tree.keys.dtype
    consts = _build_sdpa_consts(tree, dtype)
    tok = tree.levels[0].tok
    n_leaves, leaf = tok.shape[1], tok.shape[2]
    n = tree.n_tokens
    slots = torch.arange(n_leaves * leaf, device=tok.device).reshape(n_leaves, leaf)
    levels = [replace(lv, tok=torch.where(tok >= 0, slots, -1) if i == 0 else None) for i, lv in enumerate(tree.levels)]
    return leaf_tree_from_store(levels, consts.keys, consts.values, n=n, leaf=tree.leaf, fanout=tree.fanout,
                                order=_leaf_order(tok, n), stats=tree.stats, split=tree.split, qdigest=tree.qdigest)


def _nbytes(t: torch.Tensor | None) -> int:
    """Bytes of a tensor as stored: its elements times its element size (a view counts the elements it shows)."""
    return 0 if t is None else int(t.numel() * t.element_size())


def _nbytes_fp16(t: torch.Tensor | None) -> int:
    """Bytes of a tensor with its floating elements at two bytes each, integers as they are: what an fp16 store takes."""
    if t is None:
        return 0
    return int(t.numel() * (2 if t.is_floating_point() else t.element_size()))


def _level_parts(lv: GTreeLevel) -> list[torch.Tensor]:
    """The tensors of a node level that inference reads: the summaries, and the token map on the leaves."""
    return [lv.mean_k, lv.mean_v, lv.count, lv.radius] + ([lv.tok] if lv.tok is not None else [])


def _stat_parts(lv: GTreeLevel) -> list[torch.Tensor]:
    """The summary statistics of a level (build_tree's var and value correction), those it holds."""
    return [t for t in (lv.var_k, lv.vc_p, lv.vc_w, lv.vradius) if t is not None]


def tree_storage(tree: GTree) -> dict:
    """The bytes one tree holds, measured from its tensors (all KV heads of its layer), each in the dtype it is stored in.

    leaf_kv: the keys and values of the real tokens (tree.keys, tree.values; in leaf layout the rows of the store).
    leaf_pad: the padding slots of the non-empty leaves; a leaf page is written whole, so they count as stored.
    leaf_pages: the non-empty leaves over the KV heads, one page each of leaf_page_bytes (leaf slots of keys and values).
    index_leaf, index_upper: the node summaries of the leaf level (mean_k, mean_v, count, radius, and tok, the token map of
    the leaf slots) and of the levels above it. token_order: the token of every row (leaf layout only, tree.order).
    stats: the summary statistics of all levels (var_k, and the value correction's factors and radius vc_p, vc_w, vradius),
    which the summaries of gtree.attend read beyond the index; stats_fp16 counts them at two bytes each; vc_gram: the cached
    Gram matrices of the correction (gtree.attend). sdpa_store, sdpa_consts: the in-memory sdpa copies of the keys and values
    (their node-mean rows and alignment padding included) and their constants, the probe copies of the value correction
    among them; in memory only, not part of the index. The *_fp16 entries count the floating tensors of the index at two
    bytes each (the node statistics are float32 as held). nodes: node slots over the levels and heads, padding included;
    nodes_nonempty: the nodes that hold tokens. Returns ints."""
    lv0 = tree.levels[0]
    elem = int(tree.keys.element_size())
    d, dv = int(tree.keys.shape[-1]), int(tree.values.shape[-1])
    pages = int((lv0.count > 0).sum())
    slot = (d + dv) * elem
    sdpa = list(tree.sdpa.values())
    return {
        "leaf_kv": _nbytes(tree.keys) + _nbytes(tree.values),
        "leaf_pad": (pages * tree.leaf - int(lv0.count.sum())) * slot,
        "leaf_pages": pages,
        "leaf_page_bytes": tree.leaf * slot,
        "index_leaf": sum(_nbytes(t) for t in _level_parts(lv0)),
        "index_leaf_fp16": sum(_nbytes_fp16(t) for t in _level_parts(lv0)),
        "index_upper": sum(_nbytes(t) for lv in tree.levels[1:] for t in _level_parts(lv)),
        "index_upper_fp16": sum(_nbytes_fp16(t) for lv in tree.levels[1:] for t in _level_parts(lv)),
        "token_order": _nbytes(tree.order),
        "stats": sum(_nbytes(t) for lv in tree.levels for t in _stat_parts(lv)),
        "stats_fp16": sum(_nbytes_fp16(t) for lv in tree.levels for t in _stat_parts(lv)),
        "vc_gram": sum(_nbytes(g) for g in tree.vc_gram.values()),
        "sdpa_store": sum(_nbytes(c.keys) + _nbytes(c.values) for c in sdpa),
        "sdpa_consts": sum(_nbytes(c.pad) + _nbytes(c.logc) for c in sdpa),
        "nodes": sum(int(lv.count.numel()) for lv in tree.levels),
        "nodes_nonempty": sum(int((lv.count > 0).sum()) for lv in tree.levels),
    }


def tree_statistics(tree: GTree) -> dict:
    """The summary statistics a tree holds: {"var": True when every level has var_k, "vcorr_rank": the rank of the stored
    factors (0 when none), "vcorr_min_level": the lowest level that stores them}. A tree without the value correction
    reports vcorr_min_level 1, the default of build_tree, so the record of a tree is the one of its build arguments."""
    ranked = [j for j, lv in enumerate(tree.levels) if lv.vc_p is not None]
    return {"var": all(lv.var_k is not None for lv in tree.levels),
            "vcorr_rank": int(tree.levels[ranked[0]].vc_p.shape[-1]) if ranked else 0,
            "vcorr_min_level": ranked[0] if ranked else 1}
