"""Learned sub-summaries for Hierarchical Summary-Tree Attention (Fix E; `docs/math.md`): `mix_summaries` and `SummaryMix`.

A summary node A of a level is represented by m sub-summaries instead of one mean. Per cross layer and KV head there are m
learned probes p_j [D] and biases c_j. A member token t of A gets the soft assignment a_tj = softmax_j(p_j . (k_t - mu_A) + c_j)
(centred on the node's mean key, so the probes see the structure inside the node). Sub-summary j is then

    n_Aj = sum_t a_tj,   kt_Aj = sum_t a_tj k_t / n_Aj,   vt_Aj = sum_t a_tj v_t / n_Aj,

and in the softmax the node contributes m terms with logits scale q . kt_Aj + log n_Aj (plus the Jensen term of gtree.attend
with the variance of the sub-summary) and values vt_Aj. The sub-summaries are mass preserving (sum_j n_Aj = n_A, every token
is represented once), query independent, and with p = 0 and c = 0 every sub-summary is the node mean with count n_A / m, so
the softmax is the node-mean one exactly. The selection keeps the node means.

The probes belong to a cross layer and KV head and are shared by the levels. The levels below min_level keep the node mean
(their assignment is forced to the first sub-summary, the others do not exist). Memory: the assignments are computed one
level at a time and checkpointed, so only one level's gathers are alive in the backward; the outputs are the sub-summary
arrays [H, M m, D] of all levels (M nodes), about m times the node summaries of the tree.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import torch
from torch.utils.checkpoint import checkpoint

from .tree import GTree

MIX_NEG = -1e9
"""The logit of an assignment that does not exist (a sub-summary of a level below min_level): finite, as gtree.attend.NEG."""
MIX_TINY = 1e-30
"""The floor of a sub-summary count before its log and its division: an empty sub-summary has a finite, very small weight."""


@dataclass(frozen=True)
class SummaryMix:
    """The sub-summaries of one tree (mix_summaries), over all its nodes top level first, with m terms per node (node-major:
    the terms of node g are g * m ... g * m + m - 1). kt [H, T, D] float: the sub-summary keys; vt [H, T, Dv]: the values;
    logn [H, T]: log of the counts (the summary logit's log count); rad [H, T]: the radius of the node of each term (the
    Jensen clamp); live [T] bool: the terms that exist (the first one only at a level below min_level); var [H, T, D] or None:
    the per-dimension variance of each sub-summary (the Jensen term; built with var=True). m and min_level are the values the
    arrays were built with. entropy [H]: the sum over the tokens of the levels at or above min_level of the assignment entropy
    in nats (detached, diagnostics); tokens: those tokens per head; sub_count [m]: the count of each sub-summary over those
    levels, summed over heads and nodes (detached, diagnostics)."""

    m: int
    min_level: int
    kt: torch.Tensor
    vt: torch.Tensor
    logn: torch.Tensor
    rad: torch.Tensor
    live: torch.Tensor
    var: torch.Tensor | None
    entropy: torch.Tensor
    tokens: int
    sub_count: torch.Tensor

    @property
    def nodes(self) -> int:
        """The nodes of the tree the mix was built for (over all levels)."""
        return int(self.kt.shape[1]) // self.m

    def normalised_entropy(self) -> float:
        """The mean assignment entropy over the tokens, in units of log m (0 for m = 1); a diagnostic."""
        if self.m < 2 or self.tokens == 0:
            return 0.0
        return float(self.entropy.sum()) / (int(self.entropy.shape[0]) * self.tokens * math.log(self.m))

    def sub_share(self) -> list[float]:
        """The share of each sub-summary in the counts of the live levels (sums to one); a diagnostic."""
        total = float(self.sub_count.sum())
        return [float(x) / total for x in self.sub_count] if total > 0 else [0.0] * self.m


def _sub_level(keys: torch.Tensor, values: torch.Tensor, idx: torch.Tensor, vf: torch.Tensor, g: torch.Tensor,
               probes: torch.Tensor, bias: torch.Tensor, mu: torch.Tensor, live: torch.Tensor, nodes: int, block: int,
               var: bool):
    """The sub-summaries of one level, from the slots of its nodes. keys [H, N, D] and values [H, N, Dv] (the tree's rows);
    idx [H, P] long: the row of every slot (0 on padding), vf [H, P] float: 1 on the slots that hold a token; g [H, D]: the
    centring key (the mean of the tokens' keys, a constant); probes [H, m, D], bias [H, m]; mu [H, nodes, D]: the node means;
    live [m] bool; block: slots per node. Returns (kt [H, M, m, D], vt [H, M, m, Dv], logn [H, M, m], var [H, M, m, D] or an
    empty tensor, entropy [H] (the sum over the level's tokens, nats), sub count [m] (sum over heads and nodes))."""
    h, p = idx.shape
    m = probes.shape[1]
    d = keys.shape[-1]
    kc = (keys.gather(1, idx[..., None].expand(-1, -1, d)).to(probes.dtype) - g[:, None]) * vf[..., None]  # [H, P, D]
    pk = torch.einsum("hpd,hjd->hpj", kc, probes).view(h, nodes, block, m)
    pmu = torch.einsum("hmd,hjd->hmj", mu - g[:, None], probes)  # [H, M, m]
    logits = pk - pmu[:, :, None, :] + bias[:, None, None, :]
    logits = logits.masked_fill(~live, MIX_NEG)
    a = torch.softmax(logits, dim=-1) * vf.view(h, nodes, block, 1)  # [H, M, B, m]: the assignments of the tokens
    nsub = a.sum(2)  # [H, M, m]
    nn = nsub.clamp_min(MIX_TINY)
    vv = values.gather(1, idx[..., None].expand(-1, -1, values.shape[-1])).to(probes.dtype) * vf[..., None]
    kt_c = torch.einsum("hmbj,hmbd->hmjd", a, kc.view(h, nodes, block, d)) / nn[..., None]
    vt = torch.einsum("hmbj,hmbv->hmjv", a, vv.view(h, nodes, block, -1)) / nn[..., None]
    if var:  # the variance of each sub-summary about its own mean: sum_t a_tj (k_t - kt_j)^2 / n_j
        ssq = torch.einsum("hmbj,hmbd->hmjd", a, (kc * kc).view(h, nodes, block, d)) / nn[..., None]
        var_out = (ssq - kt_c * kt_c).clamp_min(0.0)
    else:
        var_out = kc.new_zeros(0)
    ent = -(a * torch.log(a.clamp_min(MIX_TINY))).sum(-1)  # [H, M, B]
    ent_sum = (ent * vf.view(h, nodes, block)).sum(dim=(1, 2))
    return kt_c + g[:, None, None, :], vt, torch.log(nn), var_out, ent_sum, nsub.sum(dim=(0, 1))


@torch.no_grad()
def _centre(keys: torch.Tensor, idx: torch.Tensor, vf: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    """[H, D] in dt: the mean key of the token slots (the centring of the probes' logits; it cancels in the sub-summaries)."""
    k = keys.gather(1, idx[..., None].expand(-1, -1, keys.shape[-1])).to(dt)
    return (k * vf[..., None]).sum(1) / vf.sum(1).clamp_min(1.0)[:, None]


def mix_summaries(tree: GTree, probes: torch.Tensor, bias: torch.Tensor, *, min_level: int = 0,
                  var: bool = False) -> SummaryMix:
    """The learned sub-summaries of a tree (module docstring). probes [H, m, D] and bias [H, m] (H the tree's KV heads, D the key
    width), in float32 or float64; the result is in their dtype. min_level: the lowest level (0 = leaves) whose nodes are
    split into the m sub-summaries; the levels below keep the node means (the first sub-summary, with the node's count).
    var: the per-dimension variance of every sub-summary (the Jensen term of gtree.attend). Differentiable in probes and
    bias; the tree's keys, values, counts and radii are constants. Raises ValueError for shapes that do not fit the tree."""
    if probes.dim() != 3 or tuple(bias.shape) != tuple(probes.shape[:2]):
        raise ValueError(f"probes [H, m, D] and bias [H, m] are needed, got {tuple(probes.shape)} and {tuple(bias.shape)}")
    h, m, d = probes.shape
    if h != tree.n_kv or d != int(tree.keys.shape[-1]):
        raise ValueError(f"probes of {h} KV heads and width {d} do not fit a tree of {tree.n_kv} heads and width "
                         f"{int(tree.keys.shape[-1])}")
    if m < 1 or not isinstance(min_level, int) or min_level < 0:
        raise ValueError(f"m must be at least 1 and min_level at least 0, got m={m} min_level={min_level}")
    with torch.autocast(device_type=probes.device.type, enabled=False):
        return _mix(tree, probes, bias, min_level, var)


def _mix(tree: GTree, probes: torch.Tensor, bias: torch.Tensor, min_level: int, var: bool) -> SummaryMix:
    dt = probes.dtype
    h, m, _ = probes.shape
    tok = tree.levels[0].tok  # [H, L, leaf]: the row of every leaf slot, -1 on padding
    n_leaves, leaf = int(tok.shape[1]), int(tok.shape[2])
    flat = tok.reshape(h, n_leaves * leaf)
    keys, values = tree.keys.detach(), tree.values.detach()
    p_max = max(lv.count.shape[1] * leaf * tree.fanout ** l for l, lv in enumerate(tree.levels))
    idx_all = torch.nn.functional.pad(flat, (0, p_max - flat.shape[1]), value=-1)
    vf_all = (idx_all >= 0).to(dt)
    idx_all = idx_all.clamp_min(0)
    g = _centre(keys, idx_all[:, : flat.shape[1]], vf_all[:, : flat.shape[1]], dt)
    kt, vt, logn, rad, live, var_t, tokens = [], [], [], [], [], [], 0
    ent_sum = torch.zeros(h, dtype=dt, device=probes.device)
    sub_count = torch.zeros(m, dtype=dt, device=probes.device)
    tokens_per_level = int((flat >= 0).sum(1)[0])
    for l, lv in enumerate(tree.levels):
        nodes = int(lv.count.shape[1])
        block = leaf * tree.fanout ** l
        width = nodes * block
        idx, vf = idx_all[:, :width], vf_all[:, :width]
        mu = lv.mean_k.to(dt)
        level_live = torch.zeros(m, dtype=torch.bool, device=probes.device)
        level_live[: (m if l >= min_level else 1)] = True
        fn = functools.partial(_sub_level, nodes=nodes, block=block, var=var)
        args = (keys, values, idx, vf, g, probes, bias, mu, level_live)
        if torch.is_grad_enabled() and (probes.requires_grad or bias.requires_grad):
            out = checkpoint(fn, *args, use_reentrant=False)
        else:
            out = fn(*args)
        k_l, v_l, n_l, var_l, ent_l, sub_l = out
        kt.append((l, k_l.reshape(h, nodes * m, -1)))
        vt.append((l, v_l.reshape(h, nodes * m, -1)))
        logn.append((l, n_l.reshape(h, nodes * m)))
        rad.append((l, lv.radius.to(dt)[:, :, None].expand(h, nodes, m).reshape(h, nodes * m)))
        live.append((l, level_live[None].expand(nodes, m).reshape(-1)))
        if var:
            var_t.append((l, var_l.reshape(h, nodes * m, -1)))
        if l >= min_level:
            ent_sum = ent_sum + ent_l.detach()
            tokens += tokens_per_level
            sub_count = sub_count + sub_l.detach()
    return SummaryMix(m=m, min_level=min_level, kt=_top_first(kt, dim=1), vt=_top_first(vt, dim=1),
                      logn=_top_first(logn, dim=1), rad=_top_first(rad, dim=1), live=_top_first(live, dim=0),
                      var=_top_first(var_t, dim=1) if var else None, entropy=ent_sum, tokens=tokens, sub_count=sub_count)


def _top_first(parts: list, dim: int) -> torch.Tensor:
    """The per-level arrays (a list of (level, array), bottom-up level indices) concatenated top level first along dim."""
    return torch.cat([x for _, x in sorted(parts, key=lambda part: -part[0])], dim=dim)


def jensen_terms(q: torch.Tensor, mix: SummaryMix, scale: float) -> torch.Tensor:
    """[H, C, T]: the second-order mass J of every sub-summary term for the query rows q [H, C, D] (float32), the same formula as
    gtree.attend._jensen: min(0.5 scale^2 sum_d q_d^2 var_d, scale |q| r_A), with the node's radius r_A of the term."""
    second = 0.5 * scale * scale * torch.einsum("hcd,htd->hct", q * q, mix.var)
    reach = scale * q.norm(dim=-1)[..., None] * mix.rad[:, None, :]
    return torch.minimum(second, reach)


def term_flags(node_flags: torch.Tensor, m: int) -> torch.Tensor:
    """[H, C, T] from [H, C, M] node flags (top level first): every term of a flagged node, node-major."""
    h, c, nodes = node_flags.shape
    return node_flags[..., None].expand(h, c, nodes, m).reshape(h, c, nodes * m)


def term_values(node_values: torch.Tensor, m: int) -> torch.Tensor:
    """[H, C, T] from [H, C, M] node values (top level first): each node's value on its m terms."""
    return term_flags(node_values, m)
