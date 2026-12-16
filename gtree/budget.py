"""gtree.budget (the gtree package): dynamic read budgets of the balanced centroid tree attention.

Dynamic read budgets of the gtree cross attention (gtree/attend.py): the number of leaves a query row reads exactly is
chosen per row, not fixed by the beams. Three rules, each usable on its own (the modes of gtree.parse_gtree, gtree/spec.py).

mass (gtree:mass:P[:CAP]). At every level a row keeps the smallest prefix of its candidates, sorted by their logits s
(s includes log count), whose softmax mass over the candidates of that level reaches P, and at least one candidate. The
candidates it keeps are expanded (or read, at the leaves); the others are summary terms, as in the fixed beams. The
widths of the levels are the physical beams of the cap CAP tokens (MASS_CAP_TOKENS by default): a row never keeps more.

log (gtree:log:B0[:N0]). The exact-token budget of a row is B(N) = B0 * max(1, log2(N / N0)) tokens, with N the context
length, and the beams are those of gtree:tok:B(N). The read grows with the log of the context, not with N.

head (gtree:head:B0[:N0[:CAP]]). A learned budget per (layer, KV head): the row's log multiplier is h = w . q + b, with q
the row's query (the one the beam search dots with the mean keys) and w, b the head of the layer and KV head (zero at the
start, so the budget starts at B(N)). Its budget is B(N) * exp(clamp(h, -log 4, log 8)) tokens, and it reads the top
round(budget / leaf) leaves of the row (at least one, at most the cap of CAP tokens; default 8 B(N), the largest budget the
clamp allows). The KV head is the unit of the head rather than the query head: the beam search, the tree and its
candidates are per KV head, and the query heads of a group already differ through q. The upper levels keep the widths
that the row's leaf count implies (head_width), so the candidates of a row are those of the log mode at the same budget
(a zero head gives the log mode's output, up to float rounding). In training the leaf choice is a soft gate
(soft_leaf_gate); see gtree.attend._beam. The read penalty of the training loss prices the budget the head requests, not the
soft gates: head_penalty_leaves gives the requested leaves R_i / leaf, and the loss adds lambda * mean log(1 + R_i / B(N)),
R_i the tokens the row reads (the requested budget clamped to one leaf at least and the beams' leaves at most, as the read
is). The soft gates then carry only the task loss's gradient to the head. Their expected reads are a diagnostic only: the
sigmoid tails over all candidates make them larger than the hard read, so pricing them would bias the head to a budget
that the hard selection does not read.

The penalty's shape is chosen by read_penalty. log (the default) is the one-sided penalty above: it only pushes the budgets
down, so the task gradient through the soft gates decides the read, and the dual update of the train script has to move
lambda across its whole range to hold a target. target is two-sided: it pulls the read to a target read / B from both sides,
with the rows free to deviate (target_mode row: each row toward the target, mean: only the mean read of the rows is priced).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

LOG_N0 = 2048
"""gtree:log and gtree:head: the context length at which the log budget is B0 (N0 of B(N))."""
MASS_CAP_TOKENS = 4096
"""gtree:mass: the exact tokens per row at most, when the spec gives no cap (the memory bound of the rule)."""
HEAD_GAIN = (-math.log(4.0), math.log(8.0))
"""gtree:head: the range of the log multiplier h, so the budget is within a factor 4 down and 8 up of B(N)."""
HEAD_CAP_FACTOR = 8.0
"""gtree:head: the default cap of the budget, in multiples of B(N) (the upper end of HEAD_GAIN)."""
VALID_FLOOR = -5e8
"""Logits below this are candidates that do not exist (gtree.attend.NEG is -1e9 for them)."""
SENTINEL_GAP = 4.0
"""soft_leaf_gate: the logit gap of the virtual candidate past the last one of a pool. A pool can end at the rank the row
reads (the fanout of the upper levels makes its size a multiple of the leaves they imply), and then the threshold of that
rank needs a logit: a virtual one SENTINEL_GAP below the last candidate. The threshold then moves with the row's k (so the
gradient reaches the head at every k) and, for a temperature well below the gap, the gates are the hard selection."""


def log_budget(n_tokens: int, b0: float, n0: int = LOG_N0) -> float:
    """B(N) = B0 * max(1, log2(N / N0)): the exact-token budget of a context of n_tokens (gtree:log)."""
    return float(b0) * max(1.0, math.log2(max(int(n_tokens), 1) / float(n0)))


def mass_keep(s_top: torch.Tensor, lse: torch.Tensor, valid_top: torch.Tensor, mass: float) -> torch.Tensor:
    """[H, C, b] bool: the candidates a row keeps at one level under mass P. s_top [H, C, b]: the logits of the top-b
    candidates of the level, sorted descending; lse [H, C, 1]: the log-sum-exp of the logits of all candidates of the level
    (their softmax normaliser); valid_top [H, C, b]: the candidates that exist. The kept candidates are the smallest prefix
    whose mass reaches `mass`: candidate j is kept while the mass before it is below P. The first one is always kept."""
    if mass >= 1.0:
        keep = valid_top.clone()
    else:
        p = torch.exp(s_top - lse)
        excl = torch.cumsum(p, dim=-1) - p
        keep = (excl < mass) & valid_top
    keep[..., 0] = True
    return keep


def head_width(k: torch.Tensor, fanout: int, levels: int, floor: int, cap: int) -> torch.Tensor:
    """[H, C] long: the candidates a row keeps at a level `levels` levels above the leaves, when it reads k leaves:
    ceil(k / fanout ** levels), at least `floor` and at most `cap` (the physical width of the level)."""
    span = fanout ** levels
    want = (k + span - 1) // span
    return want.clamp(min=floor).clamp(max=cap)


def clamp_down_ste(x: torch.Tensor, lo: float) -> torch.Tensor:
    """x clamped below at lo, with a straight-through gradient: value is max(x, lo), gradient is one everywhere."""
    return x + (x.clamp(min=lo) - x).detach()


def clamp_up_ste(x: torch.Tensor, hi: float) -> torch.Tensor:
    """x clamped above at hi, with a straight-through gradient: the value is min(x, hi), the gradient is one everywhere (a
    plain clamp has none above hi, so a row past the top of its range could never be pulled back by a penalty)."""
    return x + (x.clamp(max=hi) - x).detach()


def head_log_multiplier(qv: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """[H, C] float: the head's log multiplier h = w . q + b of the rows qv [H, C, D] (unclamped). w [H, D], b [H]."""
    return torch.einsum("hcd,hd->hc", qv.float(), w.float()) + b.float()[:, None]


def head_rows(qv: torch.Tensor, w: torch.Tensor, b: torch.Tensor, base: float, leaf: int):
    """The head's budget of the rows qv [H, C, D] (one row per query of a KV head): h = w . q + b per row, clamped to
    HEAD_GAIN, and budget = base * exp(h) in tokens. Returns (k_real [H, C], budget [H, C]) with k_real = budget / leaf, the
    continuous number of leaves (the caller clamps it to its leaves). Differentiable in qv, w and b. w [H, D], b [H]."""
    h = head_log_multiplier(qv, w, b).clamp(HEAD_GAIN[0], HEAD_GAIN[1])
    budget = float(base) * torch.exp(h)
    return budget / float(leaf), budget


def head_penalty_leaves(
    qv: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    base: float,
    leaf: int,
    *,
    ste_low: bool = False,
) -> torch.Tensor:
    """[H, C] float: the leaves the head requests for the read penalty, R_i / leaf with R_i = base * exp(h_i) the requested
    tokens of row i (h clamped below at HEAD_GAIN[0] — with STE when ste_low=True for two-sided target penalties — and above
    by clamp_up_ste at HEAD_GAIN[1])."""
    h_raw = head_log_multiplier(qv, w, b)
    h = clamp_down_ste(h_raw, HEAD_GAIN[0]) if ste_low else h_raw.clamp(min=HEAD_GAIN[0])
    h = clamp_up_ste(h, HEAD_GAIN[1])
    return float(base) * torch.exp(h) / float(leaf)


PENALTY_MODES = ("log", "target")
"""The read penalties of the head (read_penalty): log, mean log(1 + R / B); target, two-sided around a target read / B."""
TARGET_MODES = ("row", "mean")
"""The target penalty (read_penalty): row prices each row's log distance to the target, mean the log distance of the mean."""


def read_penalty(requested: torch.Tensor, mode: str = "log", target: float = 1.0, target_mode: str = "mean") -> torch.Tensor:
    """The read penalty before its weight lambda, of the requested reads requested [n] float: R_i / B > 0, the tokens each row
    requests over its nominal budget (clamped as the read is). mode log: mean_i log(1 + R_i / B), one-sided. mode target:
    target_mode row: mean_i (log(R_i / B) - log target)^2; target_mode mean: (log(mean_i R_i / B) - log target)^2. Both pull
    the read to the target from above and from below; at a zero head (R_i = B) the gradient in the head's log multiplier h is
    2 (h - log target) per row, so a target below one pushes the reads down and a target above one pushes them up."""
    if mode == "log":
        return torch.log1p(requested).mean()
    if mode != "target":
        raise ValueError(f"unknown budget penalty {mode!r}: one of {PENALTY_MODES}")
    if not float(target) > 0:
        raise ValueError(f"the budget target must be positive, got {target}")
    log_target = math.log(float(target))
    if target_mode == "row":
        return (torch.log(requested) - log_target).square().mean()
    if target_mode == "mean":
        return (torch.log(requested.mean()) - log_target).square()
    raise ValueError(f"unknown budget target mode {target_mode!r}: one of {TARGET_MODES}")


def soft_leaf_gate(a: torch.Tensor, k: torch.Tensor, temp: float):
    """The soft gate of the head mode's leaves in training. a [H, C, b]: the logits of the top-b leaf candidates of each
    row, sorted descending (with gradient); k [H, C] float in [1, b]: the continuous number of leaves of the row; temp > 0.
    The gate of candidate j is g_j = sigmoid((a_j - t) / temp), where the threshold t is the logit at the position k - 1/2
    of the sorted logits (0-based), linearly interpolated between the two neighbouring logits: for an integer k the midpoint
    of ranks k - 1 and k, so the top k are above it. Its hard limit (temp to 0) is the top round(k) leaves for every k that is
    not a half integer. The candidates that do not exist (their logit is NEG) and the logit past the last one are virtual,
    SENTINEL_GAP below the lowest real logit of the row (see the comment in the code). Returns (log g, log (1 - g), g), all
    [H, C, b]: log g = logsigmoid, the stable form of log(clamp(g, eps)), and log (1 - g) = logsigmoid(-z)."""
    b = a.shape[-1]
    valid = a > VALID_FLOOR
    # the logits of the candidates that do not exist (NEG) become virtual ones, SENTINEL_GAP below the lowest real logit of
    # the row: the rank past the pool then has a logit, and the gates of the real candidates keep their gradient
    lowest = torch.where(valid, a, torch.full_like(a, -VALID_FLOOR)).amin(-1, keepdim=True)
    a = torch.where(valid, a, lowest - SENTINEL_GAP)
    a_ext = torch.cat([a, a[..., -1:] - SENTINEL_GAP], dim=-1)  # b + 1 entries
    k_in = (k >= 1.0) & (k <= float(b))
    k = k.clamp(1.0, float(b)).detach() + (k - k.detach()) * k_in.to(k.dtype)
    r = k - 0.5  # the position of the threshold in the sorted logits, in [0.5, b - 0.5]
    j = torch.floor(r).long().clamp(0, b - 1)
    raw_frac = r - j.to(r.dtype)
    frac_in = (raw_frac >= 0.0) & (raw_frac <= 1.0)
    frac = raw_frac.clamp(0.0, 1.0).detach() + (raw_frac - raw_frac.detach()) * frac_in.to(raw_frac.dtype)
    lo = a_ext.gather(-1, j.unsqueeze(-1)).squeeze(-1)
    hi = a_ext.gather(-1, (j + 1).unsqueeze(-1)).squeeze(-1)
    thr = (1.0 - frac) * lo + frac * hi
    z = (a - thr.unsqueeze(-1)) / float(temp)
    return F.logsigmoid(z), F.logsigmoid(-z), torch.sigmoid(z)


@dataclass
class RowBudget:
    """The read budget of the rows of one gtree call (rows [H, C]: one KV head, one row per query). mass: the coverage P of
    the mass rule, or None. k_real [H, C] float and budget [H, C] float (tokens): the head's continuous leaf count and budget
    per row (head_rows), or None. pen_k [H, C] float: the leaves the head requests for the read penalty (head_penalty_leaves),
    or None; the penalty prices them clamped as the read is (gtree.attend._beam). temp: the temperature of the soft leaf gate
    (training of the head), or None for the hard selection (evaluation and every other mode)."""

    mass: float | None = None
    k_real: torch.Tensor | None = None
    budget: torch.Tensor | None = None
    pen_k: torch.Tensor | None = None
    temp: float | None = None

    def chunk(self, start: int, stop: int) -> "RowBudget":
        """The budget of the rows [start, stop) of a chunk (the mass rule has no per-row state)."""
        if self.k_real is None:
            return self
        pen = None if self.pen_k is None else self.pen_k[:, start:stop]
        return replace(self, k_real=self.k_real[:, start:stop], budget=self.budget[:, start:stop], pen_k=pen)
