"""Tree cross attention over balanced centroid trees: traversal, implementations, read sets and budgets (gtree.attend).

Traversal (beam search, per query row and KV head). The top level is scored in full (its candidates are the root's
children). A level keeps its b best candidates by s = scale * q . mean_key + log(count); the children of the kept nodes
are the candidates of the next level. The last level keeps its best leaves and reads their tokens exactly. Every
candidate that was scored and not kept is a summary term with logit s and value mean_value: its log count is in s, so
it stands for its members in the softmax mass. The output is the softmax over the exact tokens of the kept leaves and
over all summary terms, so every context token is represented exactly once: exactly, or through the one summary of
its first unexpanded ancestor. With every node kept the output equals exact attention.

Selection (the top-k) is non-differentiable; the logits that enter the softmax are, so gradients reach the queries.
Keys and values are constants: the exact-token logits and values come from gathers with a custom backward (the gathered
keys are rebuilt in the backward, not stored), so the memory of a layer is bounded by the query chunk, not by the beam.

Four implementations of the same output (tree_attend, impl). "gather" reads the exact tokens of the kept leaves through
those gathers: the inference path, where only the selected tokens are read. "dense" computes the scores of every context
token of a row chunk with one batched matmul and masks out the tokens of the leaves that were not kept. It does more
arithmetic than the gathers but no per-row gathers, so in training it is faster than gather. "sdpa" is the same softmax
as one call of torch's scaled_dot_product_attention per row chunk and KV head: the keys of the context in leaf order
followed by the node means of every level, with an additive float mask (0 on the kept tokens, log(count) on the summary
terms, -inf elsewhere). The mask carries the summary logit: SDPA scales q . mean_key by the same factor as the tokens,
so the node term is scale * q . mean_key + log(count). The keys, values and node means are concatenated once per tree
and dtype (GTree.sdpa), with the tokens packed (no padding columns: the leaf slots past the context are masked out of
the token block). to_leaf_layout stores a tree in this order from the start: its keys and values ARE the sdpa constants,
so a context holds one copy of its keys and values, and the rows of keys and values are the leaf slots (GTree.order
gives the token of each row). All three run the same beam search (same selections, same read statistics) and give the same
output and the same gradients to the queries. The dense and sdpa softmaxes run per row chunk under checkpointing, so
only the chunk's scores or mask are alive at a time. "auto" is sdpa under autograd on every device, gather otherwise
(resolve_impl).

"pages" is the implementation whose cost follows what a row reads, not the context. Per row chunk, the leaves the beam keeps
are read as whole pages: in the leaf layout a leaf's rows are contiguous, so the pages are a view of the store (no copy;
see _pages_core for the partial tail page), and the softmax runs once over those pages and the summary terms. Nothing of
the context outside the kept pages is touched, and the soft gates of the head budget are in it, so it trains on long
contexts (the sdpa form scores every token of the context per row). It gives the output and the gradients of the other
three (the same beams, the same summary terms, the Jensen terms, the value corrections and the learned summaries); the
token layout reads the same pages by a row gather (_page_leaves, _pages_core, _pages_chunk, the section "Pages" below).

Read sets. tree_read runs only the selection of the beam search (the leaves each query row keeps, the candidates scored
and the exact tokens of those leaves), and token_reads turns the kept leaves into a [H, C, N] mask of the context tokens.
A downstream reader or pointer head can reuse those exact leaf selections via `tree_read` / `token_reads`, sharing
kept leaves of its heads this way, with the same beams as the cross attention of its layer.

Dynamic budgets (gtree/budget.py). A RowBudget replaces the fixed beams of a level by a per-row count: the beams are
then the physical widths (the cap), and each row keeps its own prefix of them (the active slots; the children of inactive
slots are not candidates, and the inactive slots are summary terms like the other candidates). The mass rule keeps the
prefix that covers P of a level's softmax mass; the head rule keeps the leaves its learned budget gives. In training the
head's leaves are soft (soft gates in the dense and sdpa forms only): a leaf's exact tokens get log g and its summary term
log (1 - g), so the expected number of tokens read (_Beam.expected) is differentiable in the head. The read penalty of the
training loss prices the tokens the head requests (_Beam.tokens: its leaves clamped as the read is, see gtree/budget.py), not
the expected reads, which the sigmoid tails inflate.

Summary corrections (`GTreeOpts`; see `docs/math.md`). Both are off by default, and
with them off the code is the traversal above, bit for bit. jensen_logits and jensen_select: a summary term's logit gets
the second-order mass J of its node (_jensen), in the softmax of every implementation (jensen_logits) and in the selection
scores (jensen_select). vcorr_rank r: a summary term's value is vbar + delta, with delta the first-order correction of the
softmax-weighted mean value, clamped to the node's value radius (_vcorr_factors). Gather and dense add the corrections of
the summary weights to the output (_vcorr_sum). Sdpa has no per-row values, so it reads the normaliser from a probe column
(_sdpa_probe, _sdpa_chunk) and then adds the same corrections. The levels below vcorr_min_level keep their means.

Learned summaries (Fix E, `gtree/mix.py`; see `docs/math.md`). With `GTreeOpts.summary_mix` m > 0 and the
SummaryMix of the tree (mix_summaries, passed as mix=), a summary node is m summary terms, its sub-summaries: logits scale
q . kt_j + log n_j (plus the Jensen term of the sub-summary, with jensen_logits) and values vt_j. The selection still scores
the node means, so the beam is the same; only what an unexpanded node contributes changes. The three implementations read
the terms the same way (_gather_chunk_mix, _dense_chunk_mix, _sdpa_chunk_mix; sdpa takes the terms as its summary columns,
built once per call beside the tree's token block, _sdpa_mix_consts). The value correction is not combined with them.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .budget import RowBudget, clamp_up_ste, head_width, mass_keep, soft_leaf_gate
from .mix import SummaryMix, jensen_terms, term_flags, term_values
from .spec import BEAM_FLOOR, check_beams
from .tree import GTree, GTreeLevel, SDPA_ALIGN, _SdpaConsts, _sdpa_consts, _sdpa_probe, no_autocast

NEG = -1e9
"""Logit of an entry that must not contribute (empty node, padding, a candidate not in the beam). Finite, so the
softmax and its backward stay free of inf * 0."""
CHUNK = 128
"""Query rows per chunk of tree_attend by default. The dense implementation holds about four float32 copies of a chunk's
scores (chunk x N per KV head) at a time, so the chunk bounds its memory."""
SDPA_MASK_BYTES = 256 * 2**20
"""Bytes of the additive mask of one sdpa chunk at most (rows x KV heads x padded keys, in the keys' dtype): the rows of a
chunk are capped to fit, whatever chunk is asked for."""
PAGES_BYTES = 256 * 2**20
"""Bytes of the gathered pages of one pages chunk at most (rows x KV heads x the physical leaf slots x (D + Dv) x 4, the
float32 the pages are computed in): the rows of a chunk are capped to fit, whatever chunk is asked for."""
IMPLS = ("auto", "gather", "dense", "sdpa", "pages", "split_ref", "split_cpu", "split_cuda")
"""The implementations of tree_attend (see the module docstring; split_* are the two-block engines)."""
PROBE_CLAMP = 1e-4
"""The probe's share of the sdpa softmax is clamped to [PROBE_CLAMP, 1 - PROBE_CLAMP] before the normaliser is recovered
from it (log Z = beta + log(1 - o) - log o): a row whose estimate beta is far from log Z keeps finite values."""
NORM_FLOOR = 1e-30
"""The floor of the squared norms of the value corrections: the clamp factor rho / |delta| stays finite at delta = 0."""


@dataclass(frozen=True)
class GTreeOpts:
    """Summary corrections for tree traversal and softmax (`docs/math.md`, Fixes A and B). The defaults
    are the traversal of the earlier versions.

    jensen_logits: the logit of every summary term gets the second-order mass J of its node (Fix A, _jensen), in every
    implementation. jensen_select: the selection scores get it too (the top-b, the budgets and the gates). vcorr_rank r > 0:
    the value of a summary term is vbar + delta, with the first-order correction delta = scale P (W^T q) (Fix B), clamped to
    the node's value radius; the first r columns of the tree's factors are used, so a tree built with a larger rank serves
    a smaller one. vcorr_min_level: the lowest level (0 = the leaves) whose summaries are corrected; the levels below keep
    their means. The default 1 corrects the upper levels only, which keeps the leaves' factors (the largest) unused.

    The statistics must be in the tree: the jensen terms need var_k on every level (build_tree var=True), the correction
    needs factors of rank at least vcorr_rank at the corrected levels (build_tree vcorr_rank, vcorr_min_level). tree_attend
    and tree_read raise ValueError when they are missing.

    summary_mix m (0 = off) and summary_mix_min_level L: the learned sub-summaries (Fix E, gtree/mix.py). A summary node is then
    m terms, built by mix_summaries(tree, probes, bias, min_level=L) and passed to tree_attend as mix= (tree_read needs only
    the opts: its selection scores the node means, so it does not depend on the sub-summaries). Incompatible with vcorr_rank."""

    jensen_logits: bool = False
    jensen_select: bool = False
    vcorr_rank: int = 0
    vcorr_min_level: int = 1
    summary_mix: int = 0
    summary_mix_min_level: int = 0

    def __post_init__(self):
        if self.vcorr_rank < 0 or self.vcorr_min_level < 0:
            raise ValueError(f"vcorr_rank and vcorr_min_level must be at least 0, got {self.vcorr_rank} and "
                             f"{self.vcorr_min_level}")
        if self.summary_mix < 0 or self.summary_mix == 1 or self.summary_mix_min_level < 0:
            raise ValueError(f"summary_mix must be 0 (off) or at least 2, and summary_mix_min_level at least 0, got "
                             f"{self.summary_mix} and {self.summary_mix_min_level}")
        if self.summary_mix and self.vcorr_rank:
            raise ValueError("summary_mix (learned summaries) and vcorr_rank (the value correction of the node means) do not "
                             "combine: the sub-summaries have no node values to correct")

    @property
    def active(self) -> bool:
        """Whether a correction is on. Opts that are not active run the default traversal."""
        return self.jensen_logits or self.jensen_select or self.vcorr_rank > 0 or self.summary_mix > 0


def _active_opts(opts: GTreeOpts | None) -> GTreeOpts | None:
    """The opts when a correction is on, else None (the default code path)."""
    return opts if opts is not None and opts.active else None


def _check_mix(tree: GTree, opts: GTreeOpts | None, mix: SummaryMix | None) -> SummaryMix | None:
    """The sub-summaries of a call (mix) checked against its opts and tree: needed exactly when opts.summary_mix is set, built
    with the opts' m and minimum level, for this tree, and with the variances when the Jensen logits are on. Returns mix (None
    without learned summaries). Raises ValueError otherwise."""
    if opts is None or not opts.summary_mix:
        if mix is not None:
            raise ValueError("mix (the learned summaries) needs opts.summary_mix (GTreeOpts)")
        return None
    if mix is None:
        raise ValueError(f"opts.summary_mix={opts.summary_mix} needs the sub-summaries: pass mix=mix_summaries(tree, probes, "
                         f"bias, min_level={opts.summary_mix_min_level})")
    if mix.m != opts.summary_mix or mix.min_level != opts.summary_mix_min_level:
        raise ValueError(f"the sub-summaries are built with m={mix.m} and min_level={mix.min_level}, the opts ask for "
                         f"{opts.summary_mix} and {opts.summary_mix_min_level}")
    nodes = sum(int(lv.count.shape[1]) for lv in tree.levels)
    if tuple(mix.kt.shape[:2]) != (tree.n_kv, nodes * mix.m):
        raise ValueError(f"the sub-summaries have the shape {tuple(mix.kt.shape[:2])} of another tree, this one has "
                         f"{(tree.n_kv, nodes * mix.m)}")
    if opts.jensen_logits and mix.var is None:
        raise ValueError("the Jensen logits of the sub-summaries need mix_summaries(var=True)")
    return mix


def _check_opts(tree: GTree, opts: GTreeOpts) -> None:
    """Raises ValueError when the tree lacks a statistic that opts need (see GTreeOpts)."""
    if (opts.jensen_logits or opts.jensen_select) and any(lv.var_k is None for lv in tree.levels):
        raise ValueError("the jensen options need the key variances of every level: build the tree with build_tree(var=True)")
    if opts.vcorr_rank:
        for j, lv in enumerate(tree.levels):
            if j >= opts.vcorr_min_level and (lv.vc_p is None or lv.vc_w is None or lv.vradius is None
                                              or lv.vc_p.shape[-1] < opts.vcorr_rank):
                raise ValueError(f"the value correction of rank {opts.vcorr_rank} at level {j} needs the factors of the tree: "
                                 f"build it with build_tree(vcorr_rank >= {opts.vcorr_rank}, vcorr_min_level <= {j})")


# ------------------------------------------------------------------------------------------------- gathers with custom backward


class _GatherDot(torch.autograd.Function):
    """out[h, c, t] = q[h, c] . keys[h, idx[h, c, t]] (float32). The gathered keys are rebuilt per head in the backward,
    so only q, keys and idx are kept for it."""

    @staticmethod
    def forward(ctx, q, keys, idx):
        ctx.save_for_backward(q, keys, idx)
        out = [torch.einsum("cd,ctd->ct", q[h].float(), keys[h][idx[h]].float()) for h in range(q.shape[0])]
        return torch.stack(out)

    @staticmethod
    def backward(ctx, grad):
        q, keys, idx = ctx.saved_tensors
        gq = [torch.einsum("ct,ctd->cd", grad[h].float(), keys[h][idx[h]].float()) for h in range(q.shape[0])]
        return torch.stack(gq).to(q.dtype), None, None


class _WeightedGather(torch.autograd.Function):
    """out[h, c] = sum_t w[h, c, t] * vals[h, idx[h, c, t]] (float32). The gradient is taken for w only."""

    @staticmethod
    def forward(ctx, w, vals, idx):
        ctx.save_for_backward(w, vals, idx)
        out = [torch.einsum("ct,ctd->cd", w[h], vals[h][idx[h]].float()) for h in range(w.shape[0])]
        return torch.stack(out)

    @staticmethod
    def backward(ctx, grad):
        w, vals, idx = ctx.saved_tensors
        gw = [torch.einsum("cd,ctd->ct", grad[h].float(), vals[h][idx[h]].float()) for h in range(w.shape[0])]
        return torch.stack(gw).to(w.dtype), None, None


# ------------------------------------------------------------------------------------------------------------ the traversal


@dataclass
class _Beam:
    """The beam search of one chunk of rows. Per level (top first): the candidate node ids cands[i] [H, C, K] and their
    logits [H, C, K] (NEG for the kept, invalid and empty candidates: the summary terms are the rest). summary[i]
    [H, C, K] bool: the candidates that are summary terms (scored, not kept, not empty). kept: the leaves kept
    [H, C, b_leaf]. scored: the candidates scored [H, C]. sets: the kept node ids per level, when asked.
    Budgets (RowBudget). active [H, C, b_leaf] bool: the leaves the row reads exactly (None: all of the leaf beam, the fixed
    beams). leaf_bias [H, C, b_leaf]: the soft gates' log g of the kept leaves, and sbias[i] [H, C, K] the log (1 - g) of the
    summary logits of level i (both set for soft leaves only; then every kept leaf enters the softmax, biased, and the
    summary logits are logits with sbias added). expected [H, C]: the tokens of the kept leaves the row reads, expected
    under the gates (soft) or exactly (hard), as float. tokens [H, C]: the tokens the head requests (RowBudget.pen_k clamped
    to one leaf at least and the beams' leaves at most, times the leaf size), differentiable in the head; None without pen_k.
    jnodes (opts with jensen_logits): the Jensen term of the logits, [H, C, M] per level, top level first (sdpa's mask)."""

    cands: list[torch.Tensor]
    logits: list[torch.Tensor]
    summary: list[torch.Tensor]
    kept: torch.Tensor
    scored: torch.Tensor
    sets: list[torch.Tensor] | None
    active: torch.Tensor | None = None
    leaf_bias: torch.Tensor | None = None
    sbias: list[torch.Tensor] | None = None
    expected: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    jnodes: list[torch.Tensor] | None = None


def _jensen(q: torch.Tensor, lv: GTreeLevel, scale: float) -> torch.Tensor:
    """[H, C, M] float32: the second-order mass J_A(q) of every node A of a level, for the query rows q [H, C, D]:
    J = min(0.5 scale^2 sum_d q_d^2 var_A[d], scale |q| r_A). The first term is the second cumulant of scale q.k over the
    node's keys. For Gaussian keys with covariance S, log sum_t exp(scale q.k_t) = log n + scale q.mu + 0.5 scale^2 q^T S q
    (the mgf of a Gaussian), so the summary logit scale q.mu + log n + J is exact to second order in the query, with S
    replaced by its diagonal var_A. The clamp keeps the logit below the node's hard bound, scale (q.mu + |q| r) + log n,
    which every member meets by Cauchy-Schwarz. J is differentiable in q."""
    second = 0.5 * scale * scale * torch.einsum("hcd,hmd->hcm", q * q, lv.var_k)
    reach = scale * q.norm(dim=-1)[..., None] * lv.radius[:, None, :]
    return torch.minimum(second, reach)


@dataclass(frozen=True)
class _VcLevel:
    """The value-correction statistics of one level at one rank (_vc_level): p [H, M, Dv, r] and w [H, M, D, r] the first r
    columns of the tree's factors, gram [H, M, r, r] = p^T p, and rho [H, M] the value radius."""

    p: torch.Tensor
    w: torch.Tensor
    gram: torch.Tensor
    rho: torch.Tensor


def _vc_level(tree: GTree, j: int, rank: int) -> _VcLevel:
    """The correction statistics of level j (bottom-up index) at rank. The Gram matrices are computed once per tree and
    (level, rank), and kept on the tree (GTree.vc_gram)."""
    lv = tree.levels[j]
    key = (j, rank)
    p = lv.vc_p[..., :rank]
    gram = tree.vc_gram.get(key)
    if gram is None:
        gram = torch.einsum("hmvr,hmvs->hmrs", p, p)
        tree.vc_gram[key] = gram
    return _VcLevel(p=p, w=lv.vc_w[..., :rank], gram=gram, rho=lv.vradius)


def _vc_levels(tree: GTree, opts: GTreeOpts | None) -> list[tuple[int, int, _VcLevel]]:
    """The levels whose summaries are corrected under opts, top level first: (offset, j, stats), with offset the first node of
    level j in the top-first node order of the dense and sdpa forms (_per_node). Empty without a correction."""
    out = []
    off = 0
    for j in reversed(range(tree.depth)):
        if opts is not None and opts.vcorr_rank and j >= opts.vcorr_min_level:
            out.append((off, j, _vc_level(tree, j, opts.vcorr_rank)))
        off += tree.levels[j].count.shape[1]
    return out


def _vcorr_factors(q: torch.Tensor, vc: _VcLevel, scale: float):
    """The value corrections of the nodes of one level for the query rows q [H, C, D] (float32): t [H, C, M, r] = W^T q of
    every node, and the clamp factor fac [H, C, M] = min(1, rho / |delta|) with the correction delta = scale P t. Since
    |delta|^2 = scale^2 t^T (P^T P) t, the norm needs the Gram matrix only, not the Dv-vectors. The clamp keeps |fac delta| at
    most rho, the value radius, so a correction never leaves the ball of the member values. The first-order term of the
    softmax-weighted mean value is vbar + scale C q (C = E[(v - vbar)(k - mu)^T], the value-key cross-covariance; exact for
    Gaussian keys and values linear in them, to first order in the query otherwise). Differentiable in q."""
    t = torch.einsum("hcd,hmdr->hcmr", q, vc.w)
    pg = torch.einsum("hcmr,hmrs->hcms", t, vc.gram)
    norm = torch.sqrt((scale * scale * (pg * t).sum(-1)).clamp_min(NORM_FLOOR))
    return t, (vc.rho[:, None, :] / norm).clamp(max=1.0)


def _vcorr_sum(q: torch.Tensor, vc: _VcLevel, wm: torch.Tensor, scale: float) -> torch.Tensor:
    """[H, C, Dv]: the summary weights wm [H, C, M] of one level times the clamped corrections of its nodes, summed. It is the
    output's contribution of those summary terms beyond their means (the means are in the softmax already)."""
    t, fac = _vcorr_factors(q, vc, scale)
    u = (wm * fac)[..., None] * t
    return scale * torch.einsum("hcmr,hmvr->hcv", u, vc.p)


def _level_keep(i: int, depth: int, pos: torch.Tensor, s_det: torch.Tensor, budget: RowBudget | None,
                k_hard: torch.Tensor | None, fanout: int) -> torch.Tensor | None:
    """[H, C, b] bool: the slots of the top-b candidates pos (sorted, level i of depth levels) that the row expands under the
    budget, or None for the fixed beams. s_det [H, C, K]: the detached logits of the level's candidates. The mass rule keeps
    the prefix that covers its mass (gtree/budget.py: mass_keep). The head rule keeps the leaves of the row at the leaf level
    (k_hard [H, C]: round(budget / leaf)), and at an upper level the widths those leaves imply (head_width)."""
    if budget is None:
        return None
    b = pos.shape[-1]
    if budget.mass is not None:
        s_top = s_det.gather(-1, pos)
        lse = torch.logsumexp(s_det, dim=-1, keepdim=True)
        return mass_keep(s_top, lse, s_top > 0.5 * NEG, budget.mass)
    if i == depth - 1:
        width = k_hard
    else:
        width = head_width(k_hard, fanout, depth - 1 - i, BEAM_FLOOR, b)
    return torch.arange(b, device=pos.device) < width[..., None]


def _beam(qh: torch.Tensor, tree: GTree, beams: tuple[int, ...], scale: float, keep_sets: bool,
          budget: RowBudget | None = None, qlogit: torch.Tensor | None = None, opts: GTreeOpts | None = None) -> _Beam:
    """The beam search for the queries qh [H, C, D]. The scores are those of the module docstring; the top-k of each
    level is taken without gradient, and the summary logits keep theirs. With a budget, each row expands only the active
    slots of the top-b of each level (_level_keep): the candidates of an inactive slot are not scored, and its node is a
    summary term like any other candidate that is not expanded. The soft leaves of the head (budget.temp) keep every top-b
    leaf with the gate g = sigmoid((s - t) / temp): exact with log g, and summary with log (1 - g)
    (gtree/budget.py: soft_leaf_gate). qlogit [H, C, D] (optional, tree_attend): the queries of the logits. The selection
    (the candidates, the top-b, the budgets and the gates) always scores qh; the logits that enter the softmax score
    qlogit, with the same log(count), so a tempered qlogit sharpens the softmax and leaves the selection unchanged.
    opts (GTreeOpts, active or None): the Jensen term J is added to the selection scores (jensen_select) and to the logits
    (jensen_logits, with the logit query: J of qlogit when given)."""
    h, c, _ = qh.shape
    dev = qh.device
    f = tree.fanout
    d = tree.depth
    qf = qh.float()
    ql = None if qlogit is None else qlogit.float()
    js = opts is not None and opts.jensen_select
    jl = opts is not None and opts.jensen_logits
    jnodes = [] if jl else None
    soft = budget is not None and budget.temp is not None
    k_soft = k_hard = None
    if budget is not None and budget.k_real is not None:
        k_soft = budget.k_real.clamp(1.0, float(beams[-1]))  # at least one leaf, at most the leaf beam
        k_hard = torch.round(k_soft).long()
    tokens = None
    if budget is not None and budget.pen_k is not None:  # the same clamp as the read, with the gradient kept above it
        tokens = clamp_up_ste(budget.pen_k.clamp(min=1.0), float(beams[-1])) * tree.leaf
    kept = None  # [H, C, b] node ids of the previous level
    parent = None  # [H, C, K] bool: the candidates whose parent slot the row expands (None: every candidate)
    cands, logits, summary, sbias = [], [], [], []
    scored = torch.zeros(h, c, dtype=torch.long, device=dev)
    sets = [] if keep_sets else None
    active = leaf_bias = expected = None
    for i, b in enumerate(beams):
        lv = tree.levels[d - 1 - i]
        cnt = lv.count
        m = cnt.shape[1]
        log_cnt = torch.log(cnt.clamp_min(1).float())[:, None, :]
        base0 = scale * torch.einsum("hcd,hmd->hcm", qf, lv.mean_k) + log_cnt  # the selection's scores, without J
        j_sel = _jensen(qf, lv, scale) if js else None
        base = base0 if j_sel is None else base0 + j_sel  # the selection's scores
        if ql is None:  # the logits: the selection's scores, unless their Jensen term differs
            j_log = (j_sel if js else _jensen(qf, lv, scale)) if jl else None
            base_l = base if j_log is j_sel else (base0 if j_log is None else base0 + j_log)
        else:
            j_log = _jensen(ql, lv, scale) if jl else None
            base_l = scale * torch.einsum("hcd,hmd->hcm", ql, lv.mean_k) + log_cnt  # the logits'
            if j_log is not None:
                base_l = base_l + j_log
        if kept is None:
            cand = torch.arange(m, device=dev).expand(h, c, m)
        else:
            cand = (kept[..., None] * f + torch.arange(f, device=dev)).reshape(h, c, -1)
        k_cand = cand.shape[-1]
        valid = cnt.gather(1, cand.reshape(h, -1)).reshape(h, c, k_cand) > 0
        if parent is not None:
            valid = valid & parent
        s = base.gather(-1, cand).masked_fill(~valid, NEG)
        sl = s if base_l is base else base_l.gather(-1, cand).masked_fill(~valid, NEG)
        if jnodes is not None:
            jnodes.append(j_log)
        scored += valid.sum(-1)
        with torch.no_grad():
            pos = s.detach().topk(min(b, k_cand), dim=-1).indices
            act = _level_keep(i, d, pos, s.detach(), budget, k_hard, f)
            keep = torch.zeros(h, c, k_cand, dtype=torch.bool, device=dev).scatter_(-1, pos, True if act is None else act)
        nodes = cand.gather(-1, pos)
        cands.append(cand)
        if soft and i == d - 1:
            log_g, log_1mg, g = soft_leaf_gate(s.gather(-1, pos), k_soft, budget.temp)
            bias = torch.zeros_like(sl).scatter(-1, pos, log_1mg)
            logits.append(sl + bias)
            summary.append(valid)
            sbias.append(bias)
            leaf_bias = log_g
        else:
            logits.append(sl.masked_fill(keep, NEG))
            summary.append(valid & ~keep)
            if soft:
                sbias.append(torch.zeros_like(sl))
        if budget is not None and i == d - 1:
            weight = g if soft else act.float()
            expected = (cnt.gather(1, nodes.reshape(h, -1)).reshape(h, c, -1).float() * weight).sum(-1)
            active = act
        if act is not None and i < d - 1:
            parent = act[..., None].expand(h, c, b, f).reshape(h, c, b * f)
        kept = nodes
        if sets is not None:
            sets.append(nodes.clone() if act is None else torch.where(act, nodes, nodes[..., :1]))
    return _Beam(cands=cands, logits=logits, summary=summary, kept=kept, scored=scored, sets=sets, active=active,
                 leaf_bias=leaf_bias, sbias=sbias if soft else None, expected=expected, tokens=tokens, jnodes=jnodes)


def _gather_chunk(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, opts: GTreeOpts | None = None,
                  return_lse: bool = False):
    """The softmax of one chunk by gathers: over the exact tokens of the kept leaves (dot products and values gathered,
    custom backward) and the summary terms of the beam. With the value correction (opts), the summary weights of each
    corrected level add their corrections (_vcorr_sum, scattered to the level's nodes). Returns (out [H, C, Dv] float32,
    exact tokens read [H, C]), and with return_lse also the log-normaliser of the softmax [H, C] (tree_attend_lse)."""
    h, c, _ = qh.shape
    hidx = torch.arange(h, device=qh.device)[:, None, None]
    tok = tree.levels[0].tok[hidx, beam.kept]  # [H, C, b_leaf, leaf]
    soft = beam.leaf_bias is not None  # soft leaves (training of the head budget): every kept leaf is read, with its gate
    if beam.active is not None and not soft:  # the leaves a row does not read (a hard budget) are padding for the gathers
        tok = tok.masked_fill(~beam.active[..., None], -1)
    tok = tok.reshape(h, c, -1)  # [H, C, b_leaf * leaf]
    tvalid = tok >= 0
    idx = tok.clamp_min(0)
    exact_logits = _GatherDot.apply(qh, tree.keys, idx) * scale
    if soft:  # log g of a leaf, on each of its tokens
        leaf_log_g = beam.leaf_bias[..., None].expand(h, c, beam.leaf_bias.shape[-1], tree.leaf).reshape(h, c, -1)
        exact_logits = exact_logits + leaf_log_g
    exact_logits = exact_logits.masked_fill(~tvalid, NEG)
    logits = torch.cat([exact_logits] + beam.logits, dim=-1)
    lse = torch.logsumexp(logits, dim=-1)
    w = torch.exp(logits - lse[..., None])
    t_exact = exact_logits.shape[-1]
    out = _WeightedGather.apply(w[..., :t_exact], tree.values, idx)
    vc = {j: stats for _, j, stats in _vc_levels(tree, opts)}
    off = t_exact
    for i, (cand, sl) in enumerate(zip(beam.cands, beam.logits)):
        lv = tree.levels[tree.depth - 1 - i]
        k_cand = sl.shape[-1]
        sv = lv.mean_v[hidx, cand]
        w_lv = w[..., off: off + k_cand]
        out = out + torch.einsum("hck,hckd->hcd", w_lv, sv.float())
        if tree.depth - 1 - i in vc:  # the summary terms of this level beyond their means
            wm = torch.zeros(h, c, lv.count.shape[1], dtype=w.dtype, device=w.device).scatter(-1, cand, w_lv)
            out = out + _vcorr_sum(qh.float(), vc[tree.depth - 1 - i], wm, scale)
        off += k_cand
    if return_lse:
        return out, tvalid.sum(-1), lse
    return out, tvalid.sum(-1)


def tree_attend_lse(qh: torch.Tensor, tree: GTree, beams: tuple[int, ...], scale: float | None = None,
                    chunk: int | None = None, budget: RowBudget | None = None, impl: str = "gather"):
    """Tree cross attention of queries qh [H, C, D] that also returns the log-normaliser of the softmax, so that the tree's
    readout can be merged with other softmax parts (e.g., local windows or sink logits) by log-sum-exp. Same selection and
    summary terms as tree_attend with the gather implementation; no
    value correction, no Jensen term, no summary mixing. beams: the physical widths (check_beams);
    budget: a RowBudget with the mass rule, the fixed beams (None), or the learned head (k_real and budget; temp: the soft
    gates of training, None: the hard leaves round(k_real)). impl: "gather" (default) or any split_* two-block backend.
    Returns (out [H, C, Dv] float32, lse [H, C] float32,
    scored [H, C] int64, exact [H, C] int64). Autograd flows to qh and, with the soft gates, to k_real."""
    if impl in ("split_ref", "split_cpu", "split_cuda"):
        from .split_engine import split_tree_attend
        out, lse, sc, ex, _ = split_tree_attend(
            qh, tree, beams, scale=scale, chunk=chunk, impl=impl, budget=budget, return_lse=True,
        )
        return out, lse, sc, ex
    if qh.shape[0] != tree.n_kv:
        raise ValueError(f"queries for {qh.shape[0]} KV heads on a tree of {tree.n_kv}")
    if budget is not None and budget.temp is not None and budget.k_real is None:
        raise ValueError("the soft leaves need the head's k_real (RowBudget.temp without k_real)")
    beams = check_beams(tree, tuple(beams))
    scale = qh.shape[-1] ** -0.5 if scale is None else float(scale)
    chunk = CHUNK if chunk is None else chunk
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    dv = tree.values.shape[-1]
    if qh.shape[1] == 0:
        empty = qh.new_zeros((qh.shape[0], 0), dtype=torch.long)
        return qh.new_zeros((qh.shape[0], 0, dv), dtype=torch.float32), qh.new_zeros((qh.shape[0], 0)), empty, empty
    outs, lses, scs, exs = [], [], [], []
    for s in range(0, qh.shape[1], chunk):
        qc = qh[:, s: s + chunk]
        extra = {} if budget is None else {"budget": budget.chunk(s, s + chunk)}
        beam = _beam(qc, tree, beams, scale, False, **extra)
        o, ex, lse = _gather_chunk(qc, tree, beam, scale, None, return_lse=True)
        outs.append(o)
        lses.append(lse)
        scs.append(beam.scored)
        exs.append(ex)
    return torch.cat(outs, 1), torch.cat(lses, 1), torch.cat(scs, 1), torch.cat(exs, 1)


def _dense_core(qf: torch.Tensor, s_nodes: torch.Tensor, kept_leaf: torch.Tensor, kp: torch.Tensor, vp: torch.Tensor,
                pad: torch.Tensor, mv: torch.Tensor, scale: float, leaf_bias: torch.Tensor | None = None) -> torch.Tensor:
    """The dense-masked softmax of one row chunk. qf [H, C, D] float32; s_nodes [H, C, M]: the summary logit of every
    node of the tree (top level first, NEG where the beam makes no summary term); kept_leaf [H, C, L] bool; kp
    [H, L * leaf, D] and vp [H, L * leaf, Dv] float32: the keys and values in leaf order (slot s of leaf l at row
    l * leaf + s); pad [H, 1, L, leaf] float32: NEG on the padding slots, else 0; mv [H, M, Dv]: the mean value of every
    node. leaf_bias [H, C, L] (soft leaves, else None): the bias of each leaf's exact logits in place of the kept mask
    (log g on the kept leaves, NEG on the others). The exact tokens (kept leaves) and the summary terms are two softmaxes
    over their own max shifts (detached: the shifts cancel), merged into one. The masks are added (NEG on the slots that
    must not count), so no bool mask of chunk x N is built. Returns (out [H, C, Dv], ws [H, C, M]: the share of the softmax
    of every summary node, which the value corrections of the summary terms are weighted by)."""
    h, c, _ = qf.shape
    n_leaves = kept_leaf.shape[-1]
    keep_bias = (~kept_leaf).float() * NEG if leaf_bias is None else leaf_bias  # [H, C, L]
    logits = torch.einsum("hcd,hnd->hcn", qf * scale, kp).view(h, c, n_leaves, -1)
    logits = (logits + pad + keep_bias[..., None]).view(h, c, -1)
    m = logits.detach().amax(-1, keepdim=True)
    e = torch.exp(logits - m)
    m_s = s_nodes.detach().amax(-1, keepdim=True)
    es = torch.exp(s_nodes - m_s)
    top = torch.maximum(m, m_s)
    w, w_s = torch.exp(m - top), torch.exp(m_s - top)
    num = w * torch.einsum("hcn,hnd->hcd", e, vp) + w_s * torch.einsum("hcm,hmd->hcd", es, mv)
    den = w * e.sum(-1, keepdim=True) + w_s * es.sum(-1, keepdim=True)
    return num / den, w_s * es / den


def _dense_consts(tree: GTree) -> tuple:
    """The constants of the dense form, shared by the chunks of one call: the keys and values in leaf order (the padding
    slots hold token 0 and get a NEG bias), and the node means of all levels, top first. The keys are detached: the
    gradient of a call reaches the queries only."""
    tok = tree.levels[0].tok  # [H, L, leaf]
    h = tok.shape[0]
    perm = tok.clamp_min(0).reshape(h, -1)[..., None]
    kp = tree.keys.detach().gather(1, perm.expand(-1, -1, tree.keys.shape[-1])).float()
    vp = tree.values.detach().gather(1, perm.expand(-1, -1, tree.values.shape[-1])).float()
    pad = torch.where(tok < 0, NEG, 0.0).float()[:, None]  # [H, 1, L, leaf]
    mv = torch.cat([lv.mean_v for lv in reversed(tree.levels)], dim=1).float()
    return kp, vp, pad, mv


def _kept_leaves(tree: GTree, beam: _Beam) -> torch.Tensor:
    """[H, C, L] bool: the leaves whose tokens enter the exact softmax (their tokens are read exactly): the leaves the beam
    keeps, or with a budget its active leaves. A soft beam keeps every leaf of its top-b, each with its gate as the bias."""
    h, c, _ = beam.kept.shape
    kept_leaf = torch.zeros(h, c, tree.levels[0].count.shape[1], dtype=torch.bool, device=beam.kept.device)
    src = True if beam.active is None or beam.leaf_bias is not None else beam.active
    return kept_leaf.scatter_(-1, beam.kept, src)


def _read_counts(tree: GTree, beam: _Beam) -> torch.Tensor:
    """[H, C] long: the exact tokens a row reads, the tokens of the leaves it keeps (of its active leaves with a budget: the
    read the budget chooses, not the width of the beam)."""
    hidx = torch.arange(beam.kept.shape[0], device=beam.kept.device)[:, None, None]
    cnt = tree.levels[0].count[hidx, beam.kept]
    if beam.active is not None:
        cnt = cnt * beam.active
    return cnt.sum(-1)


def _leaf_bias_slots(tree: GTree, beam: _Beam) -> torch.Tensor:
    """[H, C, L] float32: the soft gates' bias on every leaf slot of the tree (log g on the kept leaves, NEG on the rest)."""
    h, c, _ = beam.kept.shape
    full = torch.full((h, c, tree.levels[0].count.shape[1]), NEG, dtype=torch.float32, device=beam.kept.device)
    return full.scatter(-1, beam.kept, beam.leaf_bias.float())


def _per_node(tree: GTree, beam: _Beam, values: list[torch.Tensor], fill) -> torch.Tensor:
    """[H, C, M] over the nodes of all levels, top first (the node order of the dense and sdpa constants): values[i]
    [H, C, K] at the candidates of level i (beam.cands[i]), fill everywhere else."""
    h, c, _ = beam.cands[0].shape
    dev = beam.cands[0].device
    return torch.cat([
        torch.full((h, c, tree.levels[tree.depth - 1 - i].count.shape[1]), fill, dtype=vals.dtype, device=dev)
        .scatter(-1, cand, vals) for i, (cand, vals) in enumerate(zip(beam.cands, values))], dim=-1)


def _dense_chunk(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, consts: tuple, ckpt: bool,
                 opts: GTreeOpts | None = None):
    """The dense-masked softmax of one chunk, with the beam's selections (the same as _gather_chunk). Returns
    (out [H, C, Dv] float32, exact tokens read [H, C]). With ckpt, the chunk's scores are recomputed in the backward. With
    the value correction (opts), the summary weights of each corrected level add their corrections (_vcorr_sum)."""
    s_nodes = _per_node(tree, beam, beam.logits, NEG)
    leaf_bias = None if beam.leaf_bias is None else _leaf_bias_slots(tree, beam)
    args = (qh.float(), s_nodes, _kept_leaves(tree, beam), *consts, scale, leaf_bias)
    out, ws = checkpoint(_dense_core, *args, use_reentrant=False) if ckpt else _dense_core(*args)
    for off, j, vc in _vc_levels(tree, opts):
        out = out + _vcorr_sum(qh.float(), vc, ws[..., off: off + tree.levels[j].count.shape[1]], scale)
    return out, _read_counts(tree, beam)


def _sdpa_backends(device_type: str):
    """The kernels scaled_dot_product_attention may pick for the masked chunks. On cuda: the memory-efficient kernel (it
    takes a float mask; flash does not) or the math kernel as the fallback. Elsewhere: no restriction."""
    if device_type != "cuda":
        return contextlib.nullcontext()
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


def _sdpa_core(qh: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, kept_leaf: torch.Tensor, pad: torch.Tensor,
               summary: torch.Tensor, logc: torch.Tensor, n_tok: int, n_pad: int, scale: float,
               leaf_bias: torch.Tensor | None = None, sbias: torch.Tensor | None = None,
               jbias: torch.Tensor | None = None, probe: torch.Tensor | None = None,
               force: torch.Tensor | None = None) -> torch.Tensor:
    """The masked softmax of one row chunk, by one scaled_dot_product_attention call. force [H, 1, L, leaf] bool (the evidence-access
    replay, TreeReplay): token slots that are exact for every row, in addition to the kept leaves. qh [H, C, D] in the keys' dtype;
    keys [H, S, D] and values [H, S, Dv] (_SdpaConsts); kept_leaf [H, C, L] bool; pad [H, 1, L, leaf] (0 on the leaf slots
    that hold a token, -inf on the padding); summary [H, C, M] bool and logc [H, M]: the summary terms. The additive mask
    [H, C, S] is built here: 0 on the first n_tok columns (the tokens) where their leaf is kept, log(count) on the summary
    nodes, -inf elsewhere (the padded columns included). SDPA multiplies q . key by scale, so a node column gives
    scale * q . mean_key + log(count), the summary logit. Soft leaves (the head budget in training): leaf_bias [H, C, L]
    is added to the kept tokens' columns, and sbias [H, C, M] to the summary columns (both differentiable, both None for the
    hard selection). jbias [H, C, M] (the Jensen term, None without it) is added to the summary columns too. probe [H, C]
    (the value correction, else None): the mask of the probe column at n_tok + M, the columns after it are masked out (see
    _sdpa_probe). A row with no finite column would give NaN; the caller checks that the rows read exact tokens."""
    h, c, _ = qh.shape
    width = keys.shape[1]
    neg_inf = float("-inf")
    # Written as one where and one copy per block: a where over the whole [H, C, S] block with a broadcast condition
    # is much slower on mps, and an in-place add into the strided token view is slower still.
    if force is not None:
        tokens = torch.where(kept_leaf[..., None] | force, pad, neg_inf).view(h, c, n_pad)
    elif leaf_bias is None:
        tokens = torch.where(kept_leaf[..., None], pad, neg_inf).view(h, c, n_pad)
    else:
        tokens = torch.where(kept_leaf[..., None], pad + leaf_bias[..., None], neg_inf).view(h, c, n_pad)
    m = logc.shape[1]
    mask = torch.empty((h, c, width), dtype=qh.dtype, device=qh.device)
    mask[..., :n_tok] = tokens[..., :n_tok]
    extra = sbias if jbias is None else (jbias if sbias is None else sbias + jbias)
    node_logc = logc.to(qh.dtype)[:, None, :] if extra is None else (logc[:, None, :] + extra).to(qh.dtype)
    mask[..., n_tok: n_tok + m] = torch.where(summary, node_logc, neg_inf)
    if probe is None:
        mask[..., n_tok + m:] = neg_inf
    else:
        mask[..., n_tok + m] = probe.to(qh.dtype)
        mask[..., n_tok + m + 1:] = neg_inf
    with _sdpa_backends(qh.device.type):
        out = F.scaled_dot_product_attention(qh[None], keys[None], values[None], attn_mask=mask[None], scale=scale)
    return out[0]


def _sdpa_chunk(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, consts: _SdpaConsts, ckpt: bool,
                opts: GTreeOpts | None = None):
    """The sdpa softmax of one chunk, with the beam's selections (the same as _gather_chunk). Returns (out [H, C, Dv]
    float32, exact tokens read [H, C]). With ckpt, the mask and the scores are rebuilt in the backward, so one chunk's
    mask is alive at a time.

    With the value correction (opts.vcorr_rank), the output has no per-row normaliser, so the chunk runs on the probe
    constants (_sdpa_probe): the probe column's logit is beta, the log-sum-exp of the top level's logits (a detached
    estimate of log Z within a few nats, which keeps the probe's share away from 0 and 1), and its value gives the share
    o of the probe. So log Z = beta + log(1 - o) - log(o), the mean over the real columns is out / (1 - o), and the weight
    of every summary term is exp(s - log Z), where s is its full logit (the mask's: scale q.mean_k + log count, sbias and
    the Jensen term). The corrections of the summary weights are added to the mean (_vcorr_sum)."""
    summary = _per_node(tree, beam, beam.summary, False)
    soft = (None, None) if beam.leaf_bias is None else (_leaf_bias_slots(tree, beam), _per_node(tree, beam, beam.sbias, 0.0))
    jb = None if beam.jnodes is None else torch.cat(beam.jnodes, dim=-1)  # [H, C, M], top level first
    vc = _vc_levels(tree, opts)
    if not vc:
        args = (qh.to(consts.keys.dtype), consts.keys, consts.values, _kept_leaves(tree, beam), consts.pad, summary,
                consts.logc, consts.n_tok, consts.n_pad, scale, *soft, jb)
        out = checkpoint(_sdpa_core, *args, use_reentrant=False) if ckpt else _sdpa_core(*args)
        return out.float(), _read_counts(tree, beam)
    probe = _sdpa_probe(tree, consts)
    qf = qh.float()
    s_all = scale * torch.einsum("hcd,hmd->hcm", qf, consts.keys[:, consts.n_tok: consts.n_tok + consts.m].float())
    s_all = s_all + consts.logc[:, None, :]
    if soft[1] is not None:
        s_all = s_all + soft[1]
    if jb is not None:
        s_all = s_all + jb
    top = tree.levels[-1].count.shape[1]
    beta = torch.logsumexp(s_all[..., :top], dim=-1).detach()  # the probe's logit: a detached estimate of log Z
    args = (qh.to(probe.keys.dtype), probe.keys, probe.values, _kept_leaves(tree, beam), probe.pad, summary, probe.logc,
            probe.n_tok, probe.n_pad, scale, *soft, jb, beta)
    out = checkpoint(_sdpa_core, *args, use_reentrant=False) if ckpt else _sdpa_core(*args)
    dv = consts.values.shape[-1]
    o = out[..., dv].float().clamp(PROBE_CLAMP, 1.0 - PROBE_CLAMP)  # the probe's share of the softmax
    log_z = beta + torch.log1p(-o) - torch.log(o)
    mean = out[..., :dv].float() / (1.0 - o)[..., None]  # the softmax mean over the real columns
    w = torch.exp(s_all - log_z[..., None]) * summary.float()  # the weight of every summary term (zero elsewhere)
    for off, j, stats in vc:
        mean = mean + _vcorr_sum(qf, stats, w[..., off: off + tree.levels[j].count.shape[1]], scale)
    return mean, _read_counts(tree, beam)


def _sdpa_mix_consts(consts: _SdpaConsts, mix: SummaryMix) -> _SdpaConsts:
    """The sdpa constants of a call with learned summaries: the tree's token block (rows [0, n_tok) of consts, a constant), then the
    m * M sub-summary keys and values of the call (differentiable), then zeros up to the alignment. Built once per call (not kept
    on the tree), so a call holds one more copy of the token block of its keys and values while it runs; logc is the sub-summary
    log counts, and the padding leaf slots of consts are unchanged."""
    n, t = consts.n_tok, int(mix.kt.shape[1])
    h, _, d = consts.keys.shape
    dv = consts.values.shape[-1]
    width = -(-(n + t) // SDPA_ALIGN) * SDPA_ALIGN
    rest = width - n - t
    dt = consts.keys.dtype
    keys = torch.cat([consts.keys[:, :n], mix.kt.to(dt), consts.keys.new_zeros(h, rest, d)], dim=1)
    values = torch.cat([consts.values[:, :n], mix.vt.to(dt), consts.values.new_zeros(h, rest, dv)], dim=1)
    return _SdpaConsts(keys=keys, values=values, pad=consts.pad, logc=mix.logn, n_tok=n, n_pad=consts.n_pad, m=t)


def _gather_chunk_mix(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, mix: SummaryMix, opts: GTreeOpts):
    """The softmax of one chunk by gathers, with the learned sub-summaries (Fix E): the exact tokens of the kept leaves as in
    _gather_chunk, and for every candidate of every level its m terms (keys, log counts, Jensen term and values gathered from
    the mix, the terms of the summary candidates only). Returns (out [H, C, Dv] float32, exact tokens read [H, C])."""
    h, c, _ = qh.shape
    m = mix.m
    hidx = torch.arange(h, device=qh.device)[:, None, None]
    tok = tree.levels[0].tok[hidx, beam.kept]
    if beam.active is not None:
        tok = tok.masked_fill(~beam.active[..., None], -1)
    tok = tok.reshape(h, c, -1)
    tvalid = tok >= 0
    idx = tok.clamp_min(0)
    exact_logits = (_GatherDot.apply(qh, tree.keys, idx) * scale).masked_fill(~tvalid, NEG)
    qf = qh.float()
    parts, vals = [exact_logits], []
    m_ar = torch.arange(m, device=qh.device)
    off = 0  # the nodes of the levels above (top first): the terms of a node start at (off + node) * m
    for i, (cand, summ) in enumerate(zip(beam.cands, beam.summary)):
        k_cand = cand.shape[-1]
        tid = ((off + cand)[..., None] * m + m_ar).reshape(h, c, k_cand * m)  # [H, C, K * m] term ids
        kt = mix.kt[hidx, tid].float()
        lg = scale * torch.einsum("hcd,hctd->hct", qf, kt) + mix.logn[hidx, tid]
        if opts.jensen_logits:
            second = 0.5 * scale * scale * torch.einsum("hcd,hctd->hct", qf * qf, mix.var[hidx, tid])
            reach = scale * qf.norm(dim=-1)[..., None] * mix.rad[hidx, tid]
            lg = lg + torch.minimum(second, reach)
        ok = summ[..., None].expand(h, c, k_cand, m).reshape(h, c, k_cand * m) & mix.live[tid]
        parts.append(lg.masked_fill(~ok, NEG))
        vals.append(mix.vt[hidx, tid].float())
        off += int(tree.levels[tree.depth - 1 - i].count.shape[1])
    logits = torch.cat(parts, dim=-1)
    w = torch.exp(logits - torch.logsumexp(logits, dim=-1, keepdim=True))
    t_exact = exact_logits.shape[-1]
    out = _WeightedGather.apply(w[..., :t_exact], tree.values, idx)
    pos = t_exact
    for vt in vals:
        width = vt.shape[2]
        out = out + torch.einsum("hct,hctd->hcd", w[..., pos: pos + width], vt)
        pos += width
    return out, tvalid.sum(-1)


def _dense_chunk_mix(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, consts: tuple, mix: SummaryMix, ckpt: bool,
                     opts: GTreeOpts):
    """The dense-masked softmax of one chunk with the learned sub-summaries (Fix E): the summary logits of every term of the mix
    (scale q . kt + log n, the Jensen term, the soft leaves' log (1 - g)) are masked to the terms of the summary nodes of the beam,
    and the summary values are the mix's. consts: the dense constants of the tree (_dense_consts; its node means are not used).
    Returns (out [H, C, Dv] float32, exact tokens read [H, C])."""
    m = mix.m
    summary = term_flags(_per_node(tree, beam, beam.summary, False), m) & mix.live  # [H, C, T]
    qf = qh.float()
    table = scale * torch.einsum("hcd,htd->hct", qf, mix.kt) + mix.logn[:, None, :]
    if opts.jensen_logits:
        table = table + jensen_terms(qf, mix, scale)
    if beam.leaf_bias is not None:
        table = table + term_values(_per_node(tree, beam, beam.sbias, 0.0), m)
    s_terms = table.masked_fill(~summary, NEG)
    kp, vp, pad = consts[0], consts[1], consts[2]
    leaf_bias = None if beam.leaf_bias is None else _leaf_bias_slots(tree, beam)
    args = (qf, s_terms, _kept_leaves(tree, beam), kp, vp, pad, mix.vt, scale, leaf_bias)
    out, _ = checkpoint(_dense_core, *args, use_reentrant=False) if ckpt else _dense_core(*args)
    return out, _read_counts(tree, beam)


def _sdpa_chunk_mix(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, consts: _SdpaConsts, mix: SummaryMix,
                    ckpt: bool, opts: GTreeOpts):
    """The sdpa softmax of one chunk with the learned sub-summaries (Fix E). consts: the call's constants (_sdpa_mix_consts): the
    summary columns are the m * M sub-summaries, so the mask's summary part is the terms' log counts plus the soft leaves' bias
    and the Jensen term, and the keys carry scale q . kt. Returns (out [H, C, Dv] float32, exact tokens read [H, C])."""
    m = mix.m
    summary = term_flags(_per_node(tree, beam, beam.summary, False), m) & mix.live  # [H, C, T]
    soft = (None, None)
    if beam.leaf_bias is not None:
        soft = (_leaf_bias_slots(tree, beam), term_values(_per_node(tree, beam, beam.sbias, 0.0), m))
    jb = jensen_terms(qh.float(), mix, scale) if opts.jensen_logits else None
    args = (qh.to(consts.keys.dtype), consts.keys, consts.values, _kept_leaves(tree, beam), consts.pad, summary, consts.logc,
            consts.n_tok, consts.n_pad, scale, *soft, jb)
    out = checkpoint(_sdpa_core, *args, use_reentrant=False) if ckpt else _sdpa_core(*args)
    return out.float(), _read_counts(tree, beam)


# ------------------------------------------------------------------------------------------ pages (impl "pages")


def _page_leaves(beam: _Beam):
    """The leaves whose pages a chunk reads, as (ids [H, C, w], ok [H, C, w] bool or None, bias [H, C, w] float or None). A fixed
    beam reads its kept leaves. A soft beam reads all of them, each with its gate (the bias is log g). A hard budget reads its
    active leaves: they are moved to the front of the kept leaves (a stable sort, so the order of the beam is kept), and the
    chunk reads as many slots as its most active row needs; ok marks the slots that a row reads."""
    if beam.active is None or beam.leaf_bias is not None:
        return beam.kept, None, beam.leaf_bias
    act = beam.active
    width = max(1, int(act.sum(-1).amax()))
    order = torch.sort(act.to(torch.uint8), dim=-1, descending=True, stable=True).indices[..., :width]
    return beam.kept.gather(-1, order), act.gather(-1, order), None


def _pages_table(tree: GTree) -> torch.Tensor:
    """[H, M, Dv] float32: the mean values of all nodes, top level first (the rows the summary terms of _pages_terms index)."""
    return torch.cat([lv.mean_v for lv in reversed(tree.levels)], dim=1)


def _pages_terms(tree: GTree, beam: _Beam):
    """The summary terms of a chunk without learned summaries: the logits of every candidate of every level (beam.logits: NEG on
    the expanded ones, the Jensen terms and the soft gates included, as in _gather_chunk), and the row of each candidate's node in
    _pages_table. Returns (slog [H, C, T], sidx [H, C, T] long)."""
    off = 0
    idx = []
    for i, cand in enumerate(beam.cands):
        idx.append(cand + off)
        off += int(tree.levels[tree.depth - 1 - i].count.shape[1])
    return torch.cat(beam.logits, dim=-1), torch.cat(idx, dim=-1)


def _mix_logits(q, kt, logn, var, rad, tid, ok, sbias, scale, jensen):
    """The logits of the learned sub-summary terms tid [H, C, T] of the rows q [H, C, D] (float32): scale q . kt + log n, plus the
    Jensen term of the sub-summary (jensen), plus the soft gates' bias sbias (or None); NEG where ok is False. kt, logn, var and rad
    are the tables of the mix ([H, T_all, ...]). Differentiable in q and in the mix's tables (the probes reach them)."""
    hb = torch.arange(q.shape[0], device=q.device)[:, None, None]
    lg = scale * torch.einsum("hcd,hctd->hct", q, kt[hb, tid].float()) + logn[hb, tid].float()
    if jensen:
        second = 0.5 * scale * scale * torch.einsum("hcd,hctd->hct", q * q, var[hb, tid].float())
        reach = scale * q.norm(dim=-1)[..., None] * rad[hb, tid].float()
        lg = lg + torch.minimum(second, reach)
    if sbias is not None:
        lg = lg + sbias
    return lg.masked_fill(~ok, NEG)


def _pages_mix_terms(qh: torch.Tensor, tree: GTree, beam: _Beam, mix: SummaryMix, scale: float, ckpt: bool, jensen: bool):
    """The summary terms of a chunk with learned summaries (Fix E): the m terms of every candidate, node-major and in the order of
    the candidates (the term ids of mix.kt and mix.vt), with their logits (_mix_logits). A term is a summary term when its candidate
    is one and the term exists (mix.live). Returns (slog [H, C, T], tid [H, C, T] long). With ckpt, the logits are rebuilt in the
    backward (the gathered sub-summary keys are then not kept for the whole chunk)."""
    h, c, _ = qh.shape
    m = mix.m
    m_ar = torch.arange(m, device=qh.device)
    tids, oks, sbs = [], [], []
    off = 0
    for i, (cand, summ) in enumerate(zip(beam.cands, beam.summary)):
        k = cand.shape[-1]
        tids.append(((off + cand)[..., None] * m + m_ar).reshape(h, c, k * m))
        oks.append(summ[..., None].expand(h, c, k, m).reshape(h, c, k * m))
        if beam.sbias is not None:
            sbs.append(beam.sbias[i][..., None].expand(h, c, k, m).reshape(h, c, k * m))
        off += int(tree.levels[tree.depth - 1 - i].count.shape[1])
    tid = torch.cat(tids, dim=-1)
    ok = torch.cat(oks, dim=-1) & mix.live[tid]
    sbias = torch.cat(sbs, dim=-1) if sbs else None
    args = (qh.float(), mix.kt, mix.logn, mix.var if jensen else None, mix.rad, tid, ok, sbias, scale, jensen)
    slog = checkpoint(_mix_logits, *args, use_reentrant=False) if ckpt else _mix_logits(*args)
    return slog, tid


def _pages_core(qf, keys, values, tok, ids, ok, bias, slog, sidx, vtab, scale, full):
    """The masked softmax of one row chunk over whole pages, with the summary terms (impl "pages"). qf [H, C, D] float32: the logit
    queries. keys [H, S, D] and values [H, S, Dv]: the tree's rows (the store's first n rows in the leaf layout, the tokens in the
    token layout). tok [H, L, leaf]: the token row of every leaf slot, -1 on padding. ids [H, C, w]: the leaves whose pages a row
    reads (_page_leaves); ok [H, C, w] bool or None: the slots that are read; bias [H, C, w] or None: the soft gates' log g of the
    leaves. slog [H, C, T]: the logits of the summary terms (NEG where a candidate is not one); sidx [H, C, T]: the row of each term
    in vtab [H, S', Dv] (the node means, or the learned sub-summary values). full: the number of whole pages of a leaf-layout tree
    (0 for a token layout, or when a tree has no whole page: its pages are then read by the row gather).

    With full > 0 the whole pages are a view of the first full * leaf rows of keys (no copy), read at their index (the index of a
    page past the whole ones is clamped and masked). The partial tail page, leaf full, holds the n - full * leaf rows after them: it
    is one block for all rows, its logits are the rows' dot products with the block (a small matmul, not a gather), and it counts
    for the rows that select it. Padding slots are masked by tok.

    Returns (out [H, C, Dv] float32, ws [H, C, T]: the softmax weights of the summary terms, for the value corrections)."""
    h, c, d = qf.shape
    leaf = tok.shape[2]
    dv = values.shape[-1]
    w = ids.shape[-1]
    hb = torch.arange(h, device=qf.device)[:, None, None]
    tokp = tok[hb, ids]  # [H, C, w, leaf]
    slots = tokp >= 0
    if ok is not None:
        slots = slots & ok[..., None]
    if full:
        near = ids.clamp(max=full - 1)
        kp = keys[:, : full * leaf].view(h, full, leaf, d)[hb, near].float()  # [H, C, w, leaf, D]
        vp = values[:, : full * leaf].view(h, full, leaf, dv)[hb, near].float()
        slots = slots & (ids < full)[..., None]
    else:
        rows = tokp.clamp_min(0)
        kp = keys[hb[..., None], rows].float()
        vp = values[hb[..., None], rows].float()
    e = w * leaf
    ex = torch.einsum("hcd,hcsd->hcs", qf, kp.reshape(h, c, e, d)) * scale
    ex = ex.masked_fill(~slots.reshape(h, c, e), NEG)
    if bias is not None:
        ex = ex + bias[..., None].expand(h, c, w, leaf).reshape(h, c, e)
    logits = [ex]
    t = keys.shape[1] - full * leaf if full else 0
    if t:  # the partial tail page: one block of t tokens; the rows that select it take its logits, the others mask them
        tail = ids == full
        if ok is not None:
            tail = tail & ok
        gate = torch.zeros(ids.shape, dtype=qf.dtype, device=qf.device) if bias is None else bias
        tb = torch.where(tail, gate, torch.zeros_like(gate)).sum(-1)  # [H, C]: the gate of the tail slot a row reads (at most one)
        tk = keys[:, full * leaf:].float()  # [H, t, D]
        tv = values[:, full * leaf:].float()  # [H, t, Dv]
        lt = torch.einsum("hcd,htd->hct", qf, tk) * scale + tb[..., None]
        real = (tok[:, full, :t] >= 0)[:, None, :] & tail.any(-1)[..., None]  # [H, C, t]
        logits.append(lt.masked_fill(~real, NEG))
    logits.append(slog)
    wgt = torch.softmax(torch.cat(logits, dim=-1), dim=-1)
    out = torch.einsum("hcs,hcsv->hcv", wgt[..., :e], vp.reshape(h, c, e, dv))
    if t:
        out = out + torch.einsum("hct,htv->hcv", wgt[..., e: e + t], tv)
    ws = wgt[..., wgt.shape[-1] - slog.shape[-1]:]
    sv = vtab[hb, sidx].float()  # [H, C, T, Dv]
    return out + torch.einsum("hct,hctv->hcv", ws, sv), ws


def _pages_chunk(qh: torch.Tensor, tree: GTree, beam: _Beam, scale: float, ckpt: bool, opts: GTreeOpts | None,
                 table: torch.Tensor | None, mix: SummaryMix | None = None):
    """The softmax of one chunk by pages (impl "pages", _pages_core): the leaves the beam reads as whole pages, and the summary terms
    of the candidates (their node means, _pages_table, or the learned sub-summaries of mix, _pages_mix_terms). The value corrections
    (opts.vcorr_rank) add the summary weights of each corrected level as in _gather_chunk. Returns (out [H, C, Dv] float32, exact
    tokens read [H, C]). With ckpt, the pages and the terms are rebuilt in the backward, so one chunk's pages are alive at a time."""
    qf = qh.float()
    ids, ok, bias = _page_leaves(beam)
    full = tree.n_tokens // tree.leaf if tree.order is not None else 0
    if mix is None:
        slog, sidx = _pages_terms(tree, beam)
        vtab = table
    else:
        slog, sidx = _pages_mix_terms(qh, tree, beam, mix, scale, ckpt, opts.jensen_logits)
        vtab = mix.vt
    args = (qf, tree.keys.detach(), tree.values.detach(), tree.levels[0].tok, ids, ok, bias, slog, sidx, vtab, scale, full)
    out, ws = checkpoint(_pages_core, *args, use_reentrant=False) if ckpt else _pages_core(*args)
    if mix is None:  # the value corrections of the summary terms (Fix B): the weights of a level's candidates, scattered to its nodes
        vc = {j: stats for _, j, stats in _vc_levels(tree, opts)}
        koff = 0
        for i, cand in enumerate(beam.cands):
            j = tree.depth - 1 - i
            k = cand.shape[-1]
            if j in vc:
                wm = torch.zeros(qh.shape[0], qh.shape[1], tree.levels[j].count.shape[1], dtype=ws.dtype, device=ws.device)
                out = out + _vcorr_sum(qf, vc[j], wm.scatter(-1, cand, ws[..., koff: koff + k]), scale)
            koff += k
    return out, _read_counts(tree, beam)


# ---------------------------------------------------------------------------------- evidence-access capture and replay


@dataclass
class TreeReplay:
    """The replay of one `tree_attend` call on a frozen partition with promoted tokens (`gtree.attend.forced_consts`).

    kept [H, C, L] bool and summary [H, C, M] bool: the hard partition of the control's rows (the exact leaves, and the summary
    nodes of all levels, top first), captured with tree_attend(capture=...). force [H, 1, L, leaf] bool: the token slots (leaf
    order) that every row reads exactly in addition. The summary terms of the replay are the control's, with the forced members
    taken out (forced_consts): a node with some forced members keeps one residual summary of the rest (their count and mean K/V,
    fp32 sums over the member rows), a fully promoted node disappears. keys, values [H, S, D], logc [H, M], ok [H, M] bool: the
    constants of the call. force None: nothing is promoted and the call is the control's exactly."""

    kept: torch.Tensor
    summary: torch.Tensor
    force: torch.Tensor | None = None
    keys: torch.Tensor | None = None
    values: torch.Tensor | None = None
    logc: torch.Tensor | None = None
    ok: torch.Tensor | None = None
    fcount: torch.Tensor | None = None  # [H, L] long: the forced tokens of every leaf


def token_of_row(tree: GTree) -> torch.Tensor:
    """[H, n] long: the original token held by every leaf slot (< n) of the tree: the slot's key row in a token-order tree is the
    token itself, in the leaf layout GTree.order gives the token of each row."""
    from .tree import _leaf_order
    rows = _leaf_order(tree.levels[0].tok, tree.n_tokens)  # the key row held by each leaf slot
    return rows if tree.order is None else tree.order.gather(1, rows)


def forced_slots(tree: GTree, tokens: torch.Tensor) -> torch.Tensor:
    """[H, L * leaf] bool: the leaf slots that hold the original tokens flagged in tokens [N] bool."""
    tok = tree.levels[0].tok
    h, n_leaves, leaf = tok.shape
    original = token_of_row(tree)  # [H, n]
    out = torch.zeros(h, n_leaves * leaf, dtype=torch.bool, device=tok.device)
    out[:, : original.shape[1]] = tokens.to(tok.device)[original]
    return out


def forced_consts(tree: GTree, consts: _SdpaConsts, tokens: torch.Tensor, kept: torch.Tensor, summary: torch.Tensor) -> TreeReplay:
    """The replay constants of a tree for the forced original tokens [N] bool and the captured partition: the keys, values and
    log counts of the summary terms with the forced members taken out. Node sums are fp32 sums over the member rows (the leaf
    sums of the non-forced token rows, then the children of each node), so a node that keeps a single member has exactly that
    member's key and value. Nodes without forced members keep their stored means and counts."""
    h, n_leaves, leaf = tree.levels[0].tok.shape
    n, n_pad = consts.n_tok, consts.n_pad
    force = forced_slots(tree, tokens)  # [H, n_pad]
    real = torch.zeros_like(force)
    real[:, :n] = True
    keep = real & ~force
    dev = keep.device
    k32 = torch.zeros(h, n_pad, consts.keys.shape[-1], dtype=torch.float32, device=dev)
    v32 = torch.zeros(h, n_pad, consts.values.shape[-1], dtype=torch.float32, device=dev)
    k32[:, :n] = consts.keys[:, :n].float()
    v32[:, :n] = consts.values[:, :n].float()
    w = keep[..., None].float()
    ksum = (k32 * w).view(h, n_leaves, leaf, -1).sum(2)
    vsum = (v32 * w).view(h, n_leaves, leaf, -1).sum(2)
    cnt = keep.view(h, n_leaves, leaf).sum(-1)
    f = tree.fanout
    ks, vs, cs = [], [], []
    for j in range(tree.depth):
        m = tree.levels[j].count.shape[1]
        if ksum.shape[1] != m:  # the parents of the level below, padded with empty nodes
            pad = m - ksum.shape[1]
            ksum = torch.cat([ksum, ksum.new_zeros(h, pad, ksum.shape[-1])], 1)
            vsum = torch.cat([vsum, vsum.new_zeros(h, pad, vsum.shape[-1])], 1)
            cnt = torch.cat([cnt, cnt.new_zeros(h, pad)], 1)
        ks.append(ksum)
        vs.append(vsum)
        cs.append(cnt)
        if j < tree.depth - 1:
            ksum = ksum.view(h, m // f, f, -1).sum(2)
            vsum = vsum.view(h, m // f, f, -1).sum(2)
            cnt = cnt.view(h, m // f, f).sum(2)
    top_first = list(range(tree.depth - 1, -1, -1))
    count = torch.cat([tree.levels[j].count for j in top_first], 1)
    rcnt = torch.cat([cs[j] for j in top_first], 1)
    den = rcnt.clamp_min(1)[..., None].float()
    rk = torch.cat([ks[j] for j in top_first], 1) / den
    rv = torch.cat([vs[j] for j in top_first], 1) / den
    mk = torch.cat([tree.levels[j].mean_k for j in top_first], 1).float()
    mv = torch.cat([tree.levels[j].mean_v for j in top_first], 1).float()
    changed = rcnt != count
    nk = torch.where(changed[..., None], rk, mk).to(consts.keys.dtype)
    nv = torch.where(changed[..., None], rv, mv).to(consts.values.dtype)
    keys, values = consts.keys.clone(), consts.values.clone()
    keys[:, n: n + consts.m] = nk
    values[:, n: n + consts.m] = nv
    logc = torch.where(changed, torch.log(rcnt.clamp_min(1).float()), consts.logc)
    return TreeReplay(kept=kept, summary=summary, force=force.view(h, 1, n_leaves, leaf), keys=keys, values=values, logc=logc,
                      ok=rcnt > 0, fcount=force.view(h, n_leaves, leaf).sum(-1))


def _replay_chunk(qh: torch.Tensor, tree: GTree, rep: TreeReplay, s: int, e: int, consts: _SdpaConsts, scale: float):
    """One row chunk [s, e) of a replay: the control's partition of those rows with the replay's promoted tokens and residual
    summaries, the logits of the current queries qh. Returns (out [H, C, Dv] float32, exact tokens read [H, C])."""
    kept, summ = rep.kept[:, s:e], rep.summary[:, s:e]
    keys, values, logc = (consts.keys, consts.values, consts.logc) if rep.keys is None else (rep.keys, rep.values, rep.logc)
    if rep.ok is not None:
        summ = summ & rep.ok[:, None, :]
    out = _sdpa_core(qh.to(keys.dtype), keys, values, kept, consts.pad, summ, logc, consts.n_tok, consts.n_pad, scale,
                     force=rep.force)
    ex = (tree.levels[0].count[:, None, :] * kept).sum(-1)
    if rep.fcount is not None:
        ex = ex + (rep.fcount[:, None, :] * ~kept).sum(-1)
    return out.float(), ex


def resolve_impl(impl: str, device_type: str, grad_enabled: bool) -> str:
    """The implementation tree_attend runs. "auto" is sdpa under autograd on every device (the fused masked softmax: faster
    than the dense form on cuda and mps, and than the gathers on cpu, in the benchmarks of scripts/bench_gtree_impl.py),
    and gather otherwise (inference reads only the selected tokens). The device does not change the choice; device_type
    stays in the signature for the callers that pass it."""
    if impl not in IMPLS:
        raise ValueError(f"impl must be one of {IMPLS}, got {impl!r}")
    if impl != "auto":
        return impl
    return "sdpa" if grad_enabled else "gather"


@no_autocast
def tree_attend(qh: torch.Tensor, tree: GTree, beams: tuple[int, ...], scale: float | None = None,
                chunk: int | None = None, keep_sets: bool = False, impl: str = "auto", budget: RowBudget | None = None,
                info: dict | None = None, qlogit: torch.Tensor | None = None, opts: GTreeOpts | None = None,
                mix: SummaryMix | None = None, capture: dict | None = None, replay: TreeReplay | None = None):
    """Tree cross attention of queries qh [H, C, D] (each row over the context of its own KV head; H must equal the
    tree's KV heads). Rows are independent, so the result does not depend on chunk. impl: "gather", "dense", "sdpa", "pages" or
    "auto" (see the module docstring); chunk: query rows per chunk (None: CHUNK, or for sdpa the most rows whose mask
    fits SDPA_MASK_BYTES, or for pages the most whose gathered pages fit PAGES_BYTES; a larger chunk is capped to that). Returns (out [H, C, Dv] float32, scored [H, C] int64
    (candidates scored over all levels), exact [H, C] int64 (exact tokens read), sets) where sets is the list of kept
    node ids per level when keep_sets is True, else None. Autograd flows to qh only (and, with a soft budget, to the
    budget's k_real).

    budget: the per-row read budget (RowBudget: the mass rule or the head's leaves; None: the fixed beams of `beams`, which
    are then the physical widths). info: a dict that receives, with a budget, "k" [H, C] long (the leaves each row reads
    exactly), "expected" [H, C] float (the tokens it reads: their expectation under the soft gates, else the exact count)
    and, with the budget's pen_k, "tokens" [H, C] float (the tokens the head requests for the read penalty, _Beam.tokens).
    qlogit [H, C, D] (optional): the queries whose dot products give the softmax logits (the exact tokens and the summary
    terms), when they differ from qh, e.g. qh times a learned search temperature. The beam search still selects with qh
    (the candidates, the kept leaves, the budgets and the gates), so the selection is the untempered one; the read counts
    are those of qh. Autograd flows to qh and qlogit. opts (GTreeOpts, the summary corrections; None or the defaults: the
    traversal of the earlier versions): the Jensen terms and the value correction of the summary terms, in every
    implementation; ValueError when the tree lacks a statistic they need. mix (SummaryMix, mix_summaries; needed exactly when
    opts.summary_mix is set): the learned sub-summaries of the summary nodes (Fix E), which the call reads in place of the node
    means of its summary terms; autograd reaches the probes through it.

    capture (a dict, evaluation only, impl sdpa with the plain hard traversal): receives the partition of every row, "kept"
    [H, C, L] bool, "summary" [H, C, M] bool and "exact" [H, C] long. replay (TreeReplay, the same restrictions): the call reads
    that partition instead of searching (the logits use the current queries), with replay.force promoted to exact terms and the
    residual summaries of forced_consts; without force the output is the captured call's exactly."""
    if qh.shape[0] != tree.n_kv:
        raise ValueError(f"queries for {qh.shape[0]} KV heads on a tree of {tree.n_kv}")
    if qlogit is not None and qlogit.shape != qh.shape:
        raise ValueError(f"qlogit of shape {tuple(qlogit.shape)} for queries of shape {tuple(qh.shape)}")
    beams = check_beams(tree, tuple(beams))
    scale = qh.shape[-1] ** -0.5 if scale is None else float(scale)
    impl = resolve_impl(impl, qh.device.type, torch.is_grad_enabled())
    if impl in ("split_ref", "split_cpu", "split_cuda"):
        opts_chk = _active_opts(opts)
        if opts_chk is not None:
            _check_opts(tree, opts_chk)
        mix_chk = _check_mix(tree, opts_chk, mix)
        use_fallback = (
            capture is not None
            or replay is not None
            or mix_chk is not None
        )
        if not use_fallback:
            from .split_engine import split_tree_attend
            return split_tree_attend(
                qh,
                tree,
                beams,
                scale=scale,
                chunk=chunk,
                keep_sets=keep_sets,
                impl=impl,
                budget=budget,
                info=info,
                qlogit=qlogit,
                jensen_select=bool(opts_chk is not None and opts_chk.jensen_select),
                jensen_logits=bool(opts_chk is not None and opts_chk.jensen_logits),
                vcorr_rank=opts_chk.vcorr_rank if opts_chk is not None else 0,
                vcorr_min_level=opts_chk.vcorr_min_level if opts_chk is not None else 1,
                return_lse=False,
            )
        impl = "sdpa" if (capture is not None or replay is not None) else "pages"
    dense, sdpa, pages = impl == "dense", impl == "sdpa", impl == "pages"
    if budget is not None and budget.temp is not None and not (dense or sdpa or pages):
        raise ValueError("the soft leaves of a head budget need impl dense or sdpa (or pages; gather reads the hard selection)")
    if chunk is not None and chunk < 1:
        raise ValueError("chunk must be at least 1")
    opts = _active_opts(opts)
    if opts is not None:
        _check_opts(tree, opts)
    mix = _check_mix(tree, opts, mix)
    if capture is not None or replay is not None:
        if not sdpa or opts is not None or mix is not None or (budget is not None and budget.temp is not None):
            raise ValueError("capture and replay need impl sdpa with the plain hard traversal (no corrections, no soft gates)")
        if replay is not None and replay.kept.shape[1] != qh.shape[1]:
            raise ValueError(f"replay of {replay.kept.shape[1]} rows on {qh.shape[1]} query rows")
    consts = None  # shared by the chunks of this call
    table = None  # pages: the node means of all levels (with learned summaries the chunks read mix.vt instead)
    if qh.shape[1]:
        if dense:
            consts = _dense_consts(tree)
        elif sdpa:
            consts = _sdpa_consts(tree, tree.keys.dtype)
            if mix is not None:
                consts = _sdpa_mix_consts(consts, mix)
        elif pages and mix is None:
            table = _pages_table(tree)
    if sdpa and consts is not None:
        row_bytes = qh.shape[0] * consts.keys.shape[1] * consts.keys.element_size()
        cap = max(1, SDPA_MASK_BYTES // row_bytes)
        chunk = cap if chunk is None else min(chunk, cap)
    elif pages:  # the pages of a row: the physical leaf width of the beams, in float32 (the pages are computed in it)
        row_bytes = qh.shape[0] * beams[-1] * tree.leaf * (tree.keys.shape[-1] + tree.values.shape[-1]) * 4
        cap = max(1, PAGES_BYTES // row_bytes)
        chunk = cap if chunk is None else min(chunk, cap)
    else:
        chunk = CHUNK if chunk is None else chunk
    ckpt = (dense or sdpa or pages) and torch.is_grad_enabled()
    outs, scs, exs, sets = [], [], [], None
    ks, exps, tks = [], [], []
    for s in range(0, qh.shape[1], chunk):
        qc = qh[:, s: s + chunk]
        qlc = qc if qlogit is None else qlogit[:, s: s + chunk]
        if replay is not None:  # the frozen partition: no search
            o, ex = _replay_chunk(qlc, tree, replay, s, s + chunk, consts, scale)
            outs.append(o)
            scs.append(torch.zeros(ex.shape, dtype=torch.long, device=ex.device))
            exs.append(ex)
            continue
        extra = {} if budget is None else {"budget": budget.chunk(s, s + chunk)}  # the fixed beams keep their call
        if qlogit is not None:
            extra["qlogit"] = qlc
        if opts is not None:  # the default call stays as it was
            extra["opts"] = opts
        beam = _beam(qc, tree, beams, scale, keep_sets, **extra)
        if mix is not None:  # the learned sub-summaries (Fix E): the same implementations, on the terms of the mix
            if dense:
                o, ex = _dense_chunk_mix(qlc, tree, beam, scale, consts, mix, ckpt, opts)
            elif sdpa:
                o, ex = _sdpa_chunk_mix(qlc, tree, beam, scale, consts, mix, ckpt, opts)
            elif pages:
                o, ex = _pages_chunk(qlc, tree, beam, scale, ckpt, opts, None, mix)
            else:
                o, ex = _gather_chunk_mix(qlc, tree, beam, scale, mix, opts)
        elif dense:
            o, ex = _dense_chunk(qlc, tree, beam, scale, consts, ckpt, opts)
        elif sdpa:
            o, ex = _sdpa_chunk(qlc, tree, beam, scale, consts, ckpt, opts)
        elif pages:
            o, ex = _pages_chunk(qlc, tree, beam, scale, ckpt, opts, table)
        else:
            o, ex = _gather_chunk(qlc, tree, beam, scale, opts)
        outs.append(o)
        scs.append(beam.scored)
        exs.append(ex)
        if capture is not None:
            capture.setdefault("kept", []).append(_kept_leaves(tree, beam))
            capture.setdefault("summary", []).append(_per_node(tree, beam, beam.summary, False))
            capture.setdefault("exact", []).append(ex)
        if budget is not None:
            ks.append(beam.active.sum(-1))
            exps.append(beam.expected)
        if beam.tokens is not None:
            tks.append(beam.tokens)
        if beam.sets is not None:
            sets = beam.sets if sets is None else [torch.cat([a, b], dim=1) for a, b in zip(sets, beam.sets)]
    if info is not None and budget is not None:
        info["k"] = torch.cat(ks, 1) if ks else qh.new_zeros((qh.shape[0], 0), dtype=torch.long)
        info["expected"] = torch.cat(exps, 1) if exps else qh.new_zeros((qh.shape[0], 0), dtype=torch.float32)
    if info is not None and budget is not None and budget.pen_k is not None:
        info["tokens"] = torch.cat(tks, 1) if tks else qh.new_zeros((qh.shape[0], 0), dtype=torch.float32)
    if not outs:
        dv = tree.values.shape[-1]
        zero = qh.new_zeros((qh.shape[0], 0), dtype=torch.long)
        return qh.new_zeros((qh.shape[0], 0, dv), dtype=torch.float32), zero, zero, sets
    exact = torch.cat(exs, 1)
    if capture is not None:
        for key in ("kept", "summary", "exact"):
            capture[key] = torch.cat(capture[key], 1)
    # The best candidate of every level is a non-empty node (the context is not empty), so every row keeps a leaf with
    # tokens. A row without one would softmax over no finite logit (NaN in sdpa, a uniform mix in the others).
    if int(exact.min()) == 0:
        raise RuntimeError("a query row reads no exact token: its softmax has no finite logit")
    return torch.cat(outs, 1), torch.cat(scs, 1), exact, sets


@no_autocast
@torch.no_grad()
def tree_read(qh: torch.Tensor, tree: GTree, beams: tuple[int, ...], scale: float | None = None,
              budget: RowBudget | None = None, opts: GTreeOpts | None = None):
    """The leaves that the beam search of tree_attend reads for the queries qh [H, C, D] (H = the tree's KV heads, the
    same beams, budget and scores, and the same opts: their Jensen term changes the selection). Returns (kept [H, C, L]
    bool over the L leaves of the tree, scored [H, C] int64 (candidates scored over all levels), exact [H, C] int64 (tokens
    of the kept leaves)). No values are read and nothing carries gradient: the attention pointer uses the kept leaves as its
    read set (see token_reads)."""
    if qh.shape[0] != tree.n_kv:
        raise ValueError(f"queries for {qh.shape[0]} KV heads on a tree of {tree.n_kv}")
    beams = check_beams(tree, tuple(beams))
    scale = qh.shape[-1] ** -0.5 if scale is None else float(scale)
    opts = _active_opts(opts)
    if opts is not None:
        _check_opts(tree, opts)
    beam = _beam(qh, tree, beams, scale, False, budget=budget, **({} if opts is None else {"opts": opts}))
    return _kept_leaves(tree, beam), beam.scored, _read_counts(tree, beam)


@torch.no_grad()
def token_reads(tree: GTree, kept: torch.Tensor) -> torch.Tensor:
    """[H, C, N] bool: the context tokens of the kept leaves (kept [H, C, L], from tree_read). Every real token sits in one
    leaf slot, so its leaf is found by a scatter over the leaf slots; padding slots carry no token."""
    tok = tree.levels[0].tok  # [H, L, leaf]
    h, n_leaves, leaf = tok.shape
    n = tree.n_tokens
    lid = torch.arange(n_leaves, device=tok.device)[None, :, None].expand(h, n_leaves, leaf).reshape(h, -1)
    flat = tok.reshape(h, -1)
    # A plain scatter (scatter_reduce on int64 is not implemented on mps). Each real token is in one slot; the padding
    # slots write to a spare column n that is dropped.
    dest = torch.where(flat >= 0, flat, torch.full_like(flat, n))
    leaf_of = torch.full((h, n + 1), -1, dtype=torch.long, device=tok.device)
    leaf_of = leaf_of.scatter(1, dest, lid)[:, :n]
    idx = leaf_of.clamp_min(0)[:, None, :].expand(-1, kept.shape[1], -1)
    return kept.gather(2, idx) & (leaf_of >= 0)[:, None, :]


def tree_cross_attention(q: torch.Tensor, tree: GTree, beams: tuple[int, ...], scale: float | None = None,
                         chunk: int | None = None, impl: str = "auto", opts: GTreeOpts | None = None):
    """Grouped-query form: q [R, Hq, D] with Hq = Hkv * G (the G query heads of a KV head are consecutive, as in the
    decider). Returns (out [R, Hq, Dv] float32, scored [R, Hq], exact [R, Hq]). opts: see tree_attend."""
    r, hq, dh = q.shape
    hkv = tree.n_kv
    g = hq // hkv
    qh = q.reshape(r, hkv, g, dh).permute(1, 0, 2, 3).reshape(hkv, r * g, dh)
    out, scored, exact, _ = tree_attend(qh, tree, beams, scale=scale, chunk=chunk, impl=impl, opts=opts)
    dv = out.shape[-1]
    out = out.reshape(hkv, r, g, dv).permute(1, 0, 2, 3).reshape(r, hq, dv)
    return out, scored.reshape(hkv, r, g).permute(1, 0, 2).reshape(r, hq), exact.reshape(hkv, r, g).permute(1, 0, 2).reshape(r, hq)
