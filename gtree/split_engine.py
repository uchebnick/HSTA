"""Two-block split beam-search attention engine for gtree (gtree.split_engine).

Architecture:
  Block 1 (Tree Traversal):
    Sublinear O(beam * fanout * depth) traversal over compact packed tree metadata (mean_k, mean_v,
    count, log_count, radius, optional var_k). Never scores all M nodes of a level — only active
    candidate children. Emits a TraversalPlan (kept leaf IDs, active mask, optional soft leaf_bias,
    compact summary candidate IDs & logits, and pre-accumulated summary online-softmax state
    (m_s, l_s, o_s)).

  Stage 1.5 (LeafStore / PageTable):
    Resolves selected leaf IDs via a LeafStore (ResidentLeafStore zero-copy today; TieredLeafStore
    with LRU cache & async SSD/NVMe prefetch tomorrow).

  Block 2 (Segment / Leaf Worker):
    FlashAttention-style tiled online softmax over the selected leaf pages (never materializing
    [H, C, b_leaf, leaf, D]), followed by exact log-sum-exp merge with Block 1's summary state.
    Backward recomputes softmax weights per leaf tile from (out, lse), returning exact (dQ,
    d_leaf_bias, d_sum_logits) for both tree_attend and tree_attend_lse.

Backends:
  - "split_ref":  Pure PyTorch reference of the two-block split (runs on CPU / CUDA / MPS).
  - "split_cpu":  Native C++20 SIMD (NEON/AVX2) + multi-threaded CPU engine (gtree/csrc/cpu).
  - "split_cuda": Native arch-dispatched CUDA C++ engine (sm_80 / sm_89, gtree/csrc/cuda).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from .budget import RowBudget, clamp_up_ste, head_width, mass_keep, soft_leaf_gate
from .leaf_store import LeafPageView, LeafStore, PageIOStats, ResidentLeafStore
from .spec import BEAM_FLOOR, check_beams
from .tree import GTree

SPLIT_IMPLS = ("split_ref", "split_cpu", "split_cuda")
NEG = -1e9
NEG_INF = float("-inf")


@dataclass
class PackedTreeMeta:
    """Flat, contiguous top-down representation of all tree internal nodes + leaf metadata.

    Always resident in fast memory (VRAM/RAM). Used by split_ref, split_cpu, and split_cuda.
    """

    mean_k: torch.Tensor          # [H, M_all, D] float32 contiguous
    mean_v: torch.Tensor          # [H, M_all, Dv] float32 contiguous
    count: torch.Tensor           # [H, M_all] int32 contiguous
    log_cnt: torch.Tensor         # [H, M_all] float32 contiguous
    radius: torch.Tensor          # [H, M_all] float32 contiguous
    var_k: torch.Tensor | None    # [H, M_all, D] float32 contiguous or None
    level_offsets: tuple[int, ...]  # top-down offset of each level in [0, M_all)
    level_sizes: tuple[int, ...]    # number of nodes in each top-down level
    depth: int
    fanout: int
    leaf_size: int


def pack_tree_meta(tree: GTree) -> PackedTreeMeta:
    """Packs (or returns cached) contiguous top-down tree node tables on tree's device."""
    cached = getattr(tree, "_packed_meta", None)
    has_var = all(lv.var_k is not None for lv in tree.levels)
    if cached is not None and (not has_var or cached.var_k is not None):
        return cached

    top_down = list(reversed(tree.levels))
    offsets: list[int] = []
    sizes: list[int] = []
    off = 0
    for lv in top_down:
        m = int(lv.count.shape[1])
        offsets.append(off)
        sizes.append(m)
        off += m

    mean_k = torch.cat([lv.mean_k.float() for lv in top_down], dim=1).contiguous()
    mean_v = torch.cat([lv.mean_v.float() for lv in top_down], dim=1).contiguous()
    count = torch.cat([lv.count.to(torch.int32) for lv in top_down], dim=1).contiguous()
    log_cnt = torch.log(count.clamp_min(1).float()).contiguous()
    radius = torch.cat([lv.radius.float() for lv in top_down], dim=1).contiguous()
    var_k = torch.cat([lv.var_k.float() for lv in top_down], dim=1).contiguous() if has_var else None

    meta = PackedTreeMeta(
        mean_k=mean_k,
        mean_v=mean_v,
        count=count,
        log_cnt=log_cnt,
        radius=radius,
        var_k=var_k,
        level_offsets=tuple(offsets),
        level_sizes=tuple(sizes),
        depth=tree.depth,
        fanout=tree.fanout,
        leaf_size=tree.leaf,
    )
    setattr(tree, "_packed_meta", meta)
    return meta


@dataclass
class PackedVCorrMeta:
    """Top-down packed value-key cross-covariance factors for sublinear Fix B (vcorr_rank > 0)."""

    vc_p: torch.Tensor      # [H, vc_nodes, Dv, r] float32 contiguous
    vc_w: torch.Tensor      # [H, vc_nodes, D, r] float32 contiguous
    vc_gram: torch.Tensor   # [H, vc_nodes, r, r] float32 contiguous
    vc_rho: torch.Tensor    # [H, vc_nodes] float32 contiguous
    vc_nodes: int           # top-down prefix size (sum of levels >= vcorr_min_level)
    rank: int
    min_level: int


def pack_vcorr_meta(
    tree: GTree,
    meta: PackedTreeMeta,
    vcorr_rank: int,
    vcorr_min_level: int,
) -> PackedVCorrMeta | None:
    """Packs (or returns cached) top-down vcorr factors for levels `j >= vcorr_min_level`."""
    if vcorr_rank <= 0 or vcorr_min_level >= tree.depth:
        return None
    cache = getattr(tree, "_packed_vcorr", None)
    key = (int(vcorr_rank), int(vcorr_min_level))
    if isinstance(cache, dict) and key in cache:
        return cache[key]

    levels_td = [
        lv
        for j, lv in reversed(list(enumerate(tree.levels)))
        if j >= vcorr_min_level
    ]
    if not levels_td:
        return None
    for lv in levels_td:
        if lv.vc_p is None or lv.vc_w is None or lv.vradius is None or lv.vc_p.shape[-1] < vcorr_rank:
            raise ValueError(
                f"vcorr_rank={vcorr_rank} (min_level={vcorr_min_level}) requires tree built with sufficient vcorr_rank"
            )

    vc_p = torch.cat([lv.vc_p[..., :vcorr_rank].float() for lv in levels_td], dim=1).contiguous()
    vc_w = torch.cat([lv.vc_w[..., :vcorr_rank].float() for lv in levels_td], dim=1).contiguous()
    vc_gram = torch.einsum("hmvr,hmvs->hmrs", vc_p, vc_p).contiguous()
    vc_rho = torch.cat([lv.vradius.float() for lv in levels_td], dim=1).contiguous()
    vc_nodes = int(vc_p.shape[1])

    packed = PackedVCorrMeta(
        vc_p=vc_p,
        vc_w=vc_w,
        vc_gram=vc_gram,
        vc_rho=vc_rho,
        vc_nodes=vc_nodes,
        rank=int(vcorr_rank),
        min_level=int(vcorr_min_level),
    )
    if not isinstance(cache, dict):
        cache = {}
        setattr(tree, "_packed_vcorr", cache)
    cache[key] = packed
    return packed


@dataclass
class SummaryState:
    """Online-softmax accumulator of all unexpanded summary terms emitted by Block 1."""

    m: torch.Tensor  # [H, C] float32 (max summary logit; -inf if row has no active summary)
    l: torch.Tensor  # [H, C] float32 (sum exp(s - m); 0.0 if row has no active summary)
    o: torch.Tensor  # [H, C, Dv] float32 (unnormalized sum exp(s - m) * mean_v)


@dataclass
class TraversalPlan:
    """Output contract of Block 1 (Tree Traversal) consumed by Stage 1.5 and Block 2."""

    leaf_ids: torch.Tensor               # [H, C, B_leaf] int32 selected leaf indices
    leaf_active: torch.Tensor | None     # [H, C, B_leaf] bool (None = all kept active)
    leaf_bias: torch.Tensor | None       # [H, C, B_leaf] float32 (log g for soft gates, else None)
    sum_gids: torch.Tensor               # [H, C, T_sum] int32 global node IDs in PackedTreeMeta
    sum_logits: torch.Tensor             # [H, C, T_sum] float32 (NEG where not a summary term)
    sum_valid: torch.Tensor              # [H, C, T_sum] bool
    summary_state: SummaryState          # pre-accumulated (m_s, l_s, o_s) for fast Block 2 merge
    scored: torch.Tensor                 # [H, C] int64 candidates scored across all levels
    sets: list[torch.Tensor] | None      # kept local node IDs per level (when keep_sets=True)
    expected: torch.Tensor | None = None
    tokens: torch.Tensor | None = None
    sum_needs_autograd: bool = False     # True when sum_logits carries grad (soft/jensen/qlogit)


def _jensen_candidates(
    q: torch.Tensor,
    var_cand: torch.Tensor,
    rad_cand: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Sublinear Jensen term J_A(q) computed ONLY on the K candidates [H, C, K]."""
    second = 0.5 * scale * scale * torch.einsum("hcd,hckd->hck", q * q, var_cand)
    reach = scale * q.norm(dim=-1)[..., None] * rad_cand
    return torch.minimum(second, reach)


_VCORR_NORM_FLOOR = 1e-30


def _apply_vcorr_sublinear(
    out_base: torch.Tensor,
    lse: torch.Tensor,
    qlc: torch.Tensor,
    meta: PackedTreeMeta,
    vc_meta: PackedVCorrMeta,
    sum_gids: torch.Tensor,
    sum_logits: torch.Tensor,
    sum_valid: torch.Tensor,
    scale: float,
    jensen_logits: bool,
    sum_has_grad: bool,
    c_tile: int = 32,
    t_tile: int = 16,
) -> torch.Tensor:
    """Adds exact sublinear Fix B (vcorr_rank) summary corrections over `sum_gids` tiles [H, C, T_sum].

    Preserves exact gradients for `qlc` (both through delta(qlc) and through w_u(s_u(qlc) - lse)),
    and for soft leaf gates when `sum_has_grad` is True (`sum_logits` retains gate autograd).
    """
    h, c, _ = qlc.shape
    dv = out_base.shape[-1]
    t_sum = sum_gids.shape[-1]
    if t_sum == 0 or c == 0 or vc_meta.vc_nodes <= 0:
        return out_base

    qf_all = qlc.float()
    need_recompute_s = (not sum_has_grad) and torch.is_grad_enabled() and qlc.requires_grad
    hidx = torch.arange(h, device=qlc.device)[:, None, None]
    delta_chunks: list[torch.Tensor] = []

    for c0 in range(0, c, c_tile):
        c1 = min(c, c0 + c_tile)
        qc = qf_all[:, c0:c1]
        lse_c = lse[:, c0:c1]
        acc_c = out_base.new_zeros((h, c1 - c0, dv))

        for t0 in range(0, t_sum, t_tile):
            t1 = min(t_sum, t0 + t_tile)
            gids_t = sum_gids[:, c0:c1, t0:t1]
            m_t = sum_valid[:, c0:c1, t0:t1] & (gids_t >= 0) & (gids_t < vc_meta.vc_nodes)
            if not bool(m_t.any()):
                continue
            g = gids_t.clamp(0, vc_meta.vc_nodes - 1).long()

            vc_w_t = vc_meta.vc_w[hidx, g]        # [H, ct, tt, D, r]
            vc_g_t = vc_meta.vc_gram[hidx, g]     # [H, ct, tt, r, r]
            vc_r_t = vc_meta.vc_rho[hidx, g]      # [H, ct, tt]
            vc_p_t = vc_meta.vc_p[hidx, g]        # [H, ct, tt, Dv, r]

            t_proj = torch.einsum("hcd,hctdr->hctr", qc, vc_w_t)
            pg = torch.einsum("hctr,hctrs->hcts", t_proj, vc_g_t)
            norm = torch.sqrt((scale * scale * (pg * t_proj).sum(-1)).clamp_min(_VCORR_NORM_FLOOR))
            fac = (vc_r_t / norm).clamp(max=1.0)

            if need_recompute_s:
                s_eff = scale * torch.einsum("hcd,hctd->hct", qc, meta.mean_k[hidx, g]) + meta.log_cnt[hidx, g]
                if jensen_logits and meta.var_k is not None and meta.radius is not None:
                    s_eff = s_eff + _jensen_candidates(qc, meta.var_k[hidx, g], meta.radius[hidx, g], scale)
            else:
                s_eff = sum_logits[:, c0:c1, t0:t1]

            wm = torch.where(m_t, torch.exp(s_eff - lse_c[..., None]), torch.zeros_like(s_eff))
            u = (wm * fac)[..., None] * t_proj
            acc_c = acc_c + scale * torch.einsum("hctr,hctvr->hcv", u, vc_p_t)

        delta_chunks.append(acc_c)

    delta_o = torch.cat(delta_chunks, dim=1) if len(delta_chunks) > 1 else delta_chunks[0]
    return out_base + delta_o


def _level_keep(
    i: int,
    depth: int,
    pos: torch.Tensor,
    s_det: torch.Tensor,
    budget: RowBudget | None,
    k_hard: torch.Tensor | None,
    fanout: int,
) -> torch.Tensor | None:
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


def _accumulate_summary_state(
    sum_gids: torch.Tensor,
    sum_logits: torch.Tensor,
    sum_valid: torch.Tensor,
    mean_v: torch.Tensor,
) -> SummaryState:
    """Computes exact online-softmax summary state (m_s, l_s, o_s) from compact summary terms."""
    h, c, _ = sum_gids.shape
    dv = mean_v.shape[-1]
    hidx = torch.arange(h, device=sum_gids.device)[:, None, None]
    any_valid = sum_valid.any(dim=-1)  # [H, C]
    masked = sum_logits.detach().masked_fill(~sum_valid, NEG_INF)
    m_raw = masked.amax(dim=-1)  # [H, C], -inf where no summary
    safe_m = torch.where(any_valid, m_raw, torch.zeros_like(m_raw))
    w = torch.where(sum_valid, torch.exp(masked - safe_m[..., None]), torch.zeros_like(masked))
    l_s = w.sum(dim=-1)
    sv = mean_v[hidx, sum_gids.clamp_min(0).long()]  # [H, C, T_sum, Dv]
    o_s = torch.einsum("hct,hctv->hcv", w, sv)
    m_s = torch.where(any_valid, m_raw, torch.full_like(m_raw, NEG_INF))
    return SummaryState(m=m_s, l=l_s, o=o_s)


def block1_traverse_ref(
    qh: torch.Tensor,
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
    scale: float,
    keep_sets: bool = False,
    budget: RowBudget | None = None,
    qlogit: torch.Tensor | None = None,
    jensen_select: bool = False,
    jensen_logits: bool = False,
) -> TraversalPlan:
    """Block 1 reference implementation: strictly sublinear O(beam * fanout * depth) traversal."""
    h, c, d_dim = qh.shape
    dev = qh.device
    f = meta.fanout
    depth = meta.depth
    qf = qh.float()
    ql = qf if qlogit is None else qlogit.float()
    same_q = qlogit is None
    soft = budget is not None and budget.temp is not None

    k_soft = k_hard = None
    if budget is not None and budget.k_real is not None:
        k_soft = budget.k_real.clamp(1.0, float(beams[-1]))
        k_hard = torch.round(k_soft).long()

    tokens = None
    if budget is not None and budget.pen_k is not None:
        tokens = clamp_up_ste(budget.pen_k.clamp(min=1.0), float(beams[-1])) * meta.leaf_size

    hidx = torch.arange(h, device=dev)[:, None, None]
    kept = None
    parent = None
    sum_gids_list: list[torch.Tensor] = []
    sum_logits_list: list[torch.Tensor] = []
    sum_valid_list: list[torch.Tensor] = []
    scored = torch.zeros(h, c, dtype=torch.long, device=dev)
    sets = [] if keep_sets else None
    active = leaf_bias = expected = None

    for i, b in enumerate(beams):
        off = meta.level_offsets[i]
        m = meta.level_sizes[i]
        if kept is None:
            cand = torch.arange(m, device=dev, dtype=torch.long).expand(h, c, m)
        else:
            cand = (kept[..., None] * f + torch.arange(f, device=dev, dtype=torch.long)).reshape(h, c, -1)
        k_cand = cand.shape[-1]
        gid = cand + off  # [H, C, K]

        cnt_c = meta.count[hidx, gid]
        valid = cnt_c > 0
        if parent is not None:
            valid = valid & parent

        ck = meta.mean_k[hidx, gid]  # [H, C, K, D] -- ONLY K candidates, never all M!
        lc = meta.log_cnt[hidx, gid]
        base0 = scale * torch.einsum("hcd,hckd->hck", qf, ck) + lc

        if jensen_select:
            j_sel = _jensen_candidates(qf, meta.var_k[hidx, gid], meta.radius[hidx, gid], scale)
            s_raw = base0 + j_sel
        else:
            j_sel = None
            s_raw = base0
        s = s_raw.masked_fill(~valid, NEG)

        if same_q:
            if jensen_logits == jensen_select:
                sl = s
            elif jensen_logits:
                j_log = _jensen_candidates(qf, meta.var_k[hidx, gid], meta.radius[hidx, gid], scale)
                sl = (base0 + j_log).masked_fill(~valid, NEG)
            else:
                sl = base0.masked_fill(~valid, NEG)
        else:
            base_l = scale * torch.einsum("hcd,hckd->hck", ql, ck) + lc
            if jensen_logits:
                j_log = _jensen_candidates(ql, meta.var_k[hidx, gid], meta.radius[hidx, gid], scale)
                base_l = base_l + j_log
            sl = base_l.masked_fill(~valid, NEG)

        scored = scored + valid.sum(-1)

        with torch.no_grad():
            pos = s.detach().topk(min(b, k_cand), dim=-1).indices
            act = _level_keep(i, depth, pos, s.detach(), budget, k_hard, f)
            keep = torch.zeros(h, c, k_cand, dtype=torch.bool, device=dev).scatter_(
                -1, pos, True if act is None else act
            )

        nodes = cand.gather(-1, pos)
        sum_gids_list.append(gid.to(torch.int32))
        if soft and i == depth - 1:
            log_g, log_1mg, g = soft_leaf_gate(s.gather(-1, pos), k_soft, budget.temp)
            bias = torch.zeros_like(sl).scatter(-1, pos, log_1mg)
            sum_logits_list.append((sl + bias).masked_fill(~valid, NEG))
            sum_valid_list.append(valid)
            leaf_bias = log_g
        else:
            sum_logits_list.append(sl.masked_fill(keep | ~valid, NEG))
            sum_valid_list.append(valid & ~keep)

        if budget is not None and i == depth - 1:
            weight = g if soft else act.float()
            leaf_cnt = meta.count[hidx, nodes + off].float()
            expected = (leaf_cnt * weight).sum(-1)
            active = act

        if act is not None and i < depth - 1:
            parent = act[..., None].expand(h, c, b, f).reshape(h, c, b * f)

        kept = nodes
        if sets is not None:
            sets.append(nodes.clone() if act is None else torch.where(act, nodes, nodes[..., :1]))

    sum_gids = torch.cat(sum_gids_list, dim=-1)
    sum_logits = torch.cat(sum_logits_list, dim=-1)
    sum_valid = torch.cat(sum_valid_list, dim=-1)
    summary_state = _accumulate_summary_state(sum_gids, sum_logits, sum_valid, meta.mean_v)

    return TraversalPlan(
        leaf_ids=kept.to(torch.int32),
        leaf_active=active,
        leaf_bias=leaf_bias,
        sum_gids=sum_gids,
        sum_logits=sum_logits,
        sum_valid=sum_valid,
        summary_state=summary_state,
        scored=scored,
        sets=sets,
        expected=expected,
        tokens=tokens,
        sum_needs_autograd=bool(soft),
    )


def _fetch_leaf_tile_kv(
    page_view: LeafPageView,
    ids_tile: torch.Tensor,       # [H, C, bt] int64
    active_tile: torch.Tensor | None,  # [H, C, bt] bool or None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reads a small tile of bt leaves from LeafPageView (respecting page_table if tiered/SSD)."""
    h, c, bt = ids_tile.shape
    leaf = page_view.leaf_size
    hidx = torch.arange(h, device=ids_tile.device)[:, None, None]
    tok_tile = page_view.tok[hidx, ids_tile]  # [H, C, bt, leaf]
    valid = tok_tile >= 0
    if active_tile is not None:
        valid = valid & active_tile[..., None]

    if page_view.is_contiguous_pages and page_view.page_table is not None:
        # TieredLeafStore (SSD-ready): every active leaf is mapped into keys_pages via page_table
        slots = page_view.page_table[hidx, ids_tile].clamp_min(0).long()
        kp = page_view.keys_pages[hidx, slots].float()
        vp = page_view.values_pages[hidx, slots].float()
        return kp, vp, valid

    if page_view.is_contiguous_pages and page_view.keys_pages is not None:
        full = int(page_view.keys_pages.shape[1])
        has_tail = page_view.tail_keys is not None and bool((ids_tile >= full).any())
        if not has_tail:
            near = ids_tile.clamp(max=full - 1)
            kp = page_view.keys_pages[hidx, near].float()
            vp = page_view.values_pages[hidx, near].float()
            return kp, vp, valid & (ids_tile < full)[..., None]
        # Mixed whole pages + partial tail page: fall back to tok gather for this tile
        rows = tok_tile.clamp_min(0)
        kp = page_view.keys_flat[hidx[..., None], rows].float()
        vp = page_view.values_flat[hidx[..., None], rows].float()
        return kp, vp, valid

    # Token layout
    rows = tok_tile.clamp_min(0)
    kp = page_view.keys_flat[hidx[..., None], rows].float()
    vp = page_view.values_flat[hidx[..., None], rows].float()
    return kp, vp, valid


def _block2_leaf_worker_fwd_ref(
    ql: torch.Tensor,
    page_view: LeafPageView,
    leaf_ids: torch.Tensor,
    leaf_active: torch.Tensor | None,
    leaf_bias: torch.Tensor | None,
    summary_state: SummaryState,
    scale: float,
    leaf_tile: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block 2 Forward (PyTorch reference): tiled online softmax over leaves + LSE merge with summaries."""
    h, c, _ = ql.shape
    dv = page_view.values_flat.shape[-1]
    b_leaf = leaf_ids.shape[-1]
    leaf = page_view.leaf_size
    dev = ql.device
    qf = ql.float()
    ids_l = leaf_ids.long()
    use_active = leaf_active if leaf_bias is None else None

    m_e = torch.full((h, c), NEG_INF, dtype=torch.float32, device=dev)
    l_e = torch.zeros((h, c), dtype=torch.float32, device=dev)
    o_e = torch.zeros((h, c, dv), dtype=torch.float32, device=dev)

    for b0 in range(0, b_leaf, leaf_tile):
        b1 = min(b_leaf, b0 + leaf_tile)
        bt = b1 - b0
        ids_t = ids_l[..., b0:b1]
        act_t = None if use_active is None else use_active[..., b0:b1]
        kp, vp, valid = _fetch_leaf_tile_kv(page_view, ids_t, act_t)  # [H, C, bt, leaf, D/Dv]
        s_tile = torch.einsum("hcd,hcbad->hcba", qf, kp) * scale
        if leaf_bias is not None:
            s_tile = s_tile + leaf_bias[..., b0:b1, None].float()
        s_flat = s_tile.reshape(h, c, bt * leaf)
        v_flat = valid.reshape(h, c, bt * leaf)
        s_masked = s_flat.masked_fill(~v_flat, NEG_INF)
        any_v = v_flat.any(dim=-1)
        m_tile = s_masked.amax(dim=-1)
        m_new = torch.maximum(m_e, m_tile)
        safe_m_new = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
        alpha = torch.where(torch.isfinite(m_e), torch.exp(m_e - safe_m_new), torch.zeros_like(m_e))
        w_tile = torch.where(v_flat, torch.exp(s_masked - safe_m_new[..., None]), torch.zeros_like(s_masked))
        l_e = l_e * alpha + w_tile.sum(dim=-1)
        o_e = o_e * alpha[..., None] + torch.einsum("hct,hctv->hcv", w_tile, vp.reshape(h, c, bt * leaf, dv))
        m_e = torch.where(any_v | torch.isfinite(m_e), m_new, m_e)

    # Exact LSE merge with Block 1 summary state
    m_s, l_s, o_s = summary_state.m, summary_state.l, summary_state.o
    m_tot = torch.maximum(m_e, m_s)
    safe_mt = torch.where(torch.isfinite(m_tot), m_tot, torch.zeros_like(m_tot))
    a_e = torch.where(torch.isfinite(m_e), torch.exp(m_e - safe_mt), torch.zeros_like(m_e))
    a_s = torch.where(torch.isfinite(m_s), torch.exp(m_s - safe_mt), torch.zeros_like(m_s))
    l_tot = l_e * a_e + l_s * a_s
    lse = safe_mt + torch.log(l_tot.clamp_min(1e-30))
    out = (o_e * a_e[..., None] + o_s * a_s[..., None]) / l_tot.clamp_min(1e-30)[..., None]
    return out, lse


def _block2_leaf_worker_bwd_ref(
    d_out: torch.Tensor | None,
    d_lse: torch.Tensor | None,
    ql: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    page_view: LeafPageView,
    meta: PackedTreeMeta,
    leaf_ids: torch.Tensor,
    leaf_active: torch.Tensor | None,
    leaf_bias: torch.Tensor | None,
    sum_gids: torch.Tensor,
    sum_logits: torch.Tensor,
    sum_valid: torch.Tensor,
    scale: float,
    need_d_leaf_bias: bool,
    need_d_sum_logits: bool,
    leaf_tile: int = 8,
    jensen_logits: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Block 2 Backward (PyTorch reference): recomputed Flash-style backward over leaf tiles + summary terms."""
    h, c, d_dim = ql.shape
    dv = out.shape[-1]
    b_leaf = leaf_ids.shape[-1]
    leaf = page_view.leaf_size
    dev = ql.device
    qf = ql.float()
    do = torch.zeros_like(out, dtype=torch.float32) if d_out is None else d_out.float()
    d_row = (do * out.float()).sum(dim=-1)  # [H, C]
    if d_lse is not None:
        d_row = d_row - d_lse.float()

    ids_l = leaf_ids.long()
    use_active = leaf_active if leaf_bias is None else None
    d_ql = torch.zeros((h, c, d_dim), dtype=torch.float32, device=dev)
    d_lb = torch.zeros((h, c, b_leaf), dtype=torch.float32, device=dev) if need_d_leaf_bias else None

    for b0 in range(0, b_leaf, leaf_tile):
        b1 = min(b_leaf, b0 + leaf_tile)
        bt = b1 - b0
        ids_t = ids_l[..., b0:b1]
        act_t = None if use_active is None else use_active[..., b0:b1]
        kp, vp, valid = _fetch_leaf_tile_kv(page_view, ids_t, act_t)
        s_tile = torch.einsum("hcd,hcbad->hcba", qf, kp) * scale
        if leaf_bias is not None:
            s_tile = s_tile + leaf_bias[..., b0:b1, None].float()
        p_tile = torch.where(valid, torch.exp(s_tile - lse[..., None, None]), torch.zeros_like(s_tile))
        dp_tile = torch.einsum("hcv,hcbav->hcba", do, vp)
        ds_tile = p_tile * (dp_tile - d_row[..., None, None])
        d_ql = d_ql + scale * torch.einsum("hcba,hcbad->hcd", ds_tile, kp)
        if d_lb is not None:
            d_lb[..., b0:b1] = ds_tile.sum(dim=-1)

    # Summary terms backward
    hidx = torch.arange(h, device=dev)[:, None, None]
    gids_l = sum_gids.clamp_min(0).long()
    sv = meta.mean_v[hidx, gids_l]  # [H, C, T_sum, Dv]
    p_sum = torch.where(sum_valid, torch.exp(sum_logits.detach() - lse[..., None]), torch.zeros_like(sum_logits))
    dp_sum = torch.einsum("hcv,hctv->hct", do, sv)
    ds_sum = p_sum * (dp_sum - d_row[..., None])

    if need_d_sum_logits:
        d_sum_logits = ds_sum
    else:
        # Directly fold summary dQ when sum_logits does not carry autograd
        sk = meta.mean_k[hidx, gids_l]
        d_ql = d_ql + scale * torch.einsum("hct,hctd->hcd", ds_sum, sk)
        if jensen_logits and meta.var_k is not None and meta.radius is not None:
            vk = meta.var_k[hidx, gids_l]
            rad = meta.radius[hidx, gids_l]
            q_norm = qf.norm(dim=-1, keepdim=True)  # [H, C, 1]
            second = 0.5 * scale * scale * torch.einsum("hcd,hctd->hct", qf * qf, vk)
            reach = scale * q_norm * rad
            w_var = torch.where(
                second < reach,
                ds_sum * (scale * scale),
                torch.where(second == reach, ds_sum * (0.5 * scale * scale), torch.zeros_like(ds_sum)),
            )
            inv_qn = torch.where(q_norm > 1e-12, 1.0 / q_norm.clamp_min(1e-12), torch.zeros_like(q_norm))
            w_rad = torch.where(
                reach < second,
                ds_sum * scale * rad * inv_qn,
                torch.where(second == reach, ds_sum * (0.5 * scale * rad) * inv_qn, torch.zeros_like(ds_sum)),
            )
            d_ql = d_ql + torch.einsum("hct,hctd,hcd->hcd", w_var, vk, qf) + (w_rad.sum(dim=-1, keepdim=True) * qf)
        d_sum_logits = None

    return d_ql.to(ql.dtype), d_lb, d_sum_logits


class _SplitLeafWorkerFn(torch.autograd.Function):
    """Differentiable bridge between Block 1 outputs and Block 2 (ref / cpu / cuda)."""

    @staticmethod
    def forward(
        ctx,
        ql: torch.Tensor,
        leaf_bias: torch.Tensor | None,
        sum_logits: torch.Tensor,
        page_view: LeafPageView,
        meta: PackedTreeMeta,
        leaf_ids: torch.Tensor,
        leaf_active: torch.Tensor | None,
        sum_gids: torch.Tensor,
        sum_valid: torch.Tensor,
        summary_state: SummaryState,
        scale: float,
        backend: str,
        need_d_sum_logits: bool,
        leaf_store: LeafStore | None,
        jensen_logits: bool = False,
    ):
        if backend == "split_cpu":
            from .backends.cpu_backend import cpu_leaf_worker_fwd
            out, lse = cpu_leaf_worker_fwd(
                ql, page_view, leaf_ids, leaf_active, leaf_bias, summary_state, scale
            )
        elif backend == "split_cuda":
            from .backends.cuda_backend import cuda_leaf_worker_fwd
            out, lse = cuda_leaf_worker_fwd(
                ql, page_view, leaf_ids, leaf_active, leaf_bias, summary_state, scale
            )
        else:
            out, lse = _block2_leaf_worker_fwd_ref(
                ql, page_view, leaf_ids, leaf_active, leaf_bias, summary_state, scale
            )

        ctx.page_view = page_view
        ctx.leaf_store = leaf_store if page_view.page_table is not None else None
        ctx.meta = meta
        ctx.scale = scale
        ctx.backend = backend
        ctx.need_d_sum_logits = need_d_sum_logits
        ctx.jensen_logits = bool(jensen_logits)
        ctx.has_leaf_bias = leaf_bias is not None
        ctx.has_leaf_active = leaf_active is not None
        ctx.save_for_backward(
            ql,
            out,
            lse,
            leaf_ids,
            sum_gids,
            sum_logits.detach(),
            sum_valid,
            leaf_bias if leaf_bias is not None else torch.empty(0, device=ql.device),
            leaf_active if leaf_active is not None else torch.empty(0, dtype=torch.bool, device=ql.device),
        )
        return out, lse

    @staticmethod
    def backward(ctx, d_out, d_lse):
        ql, out, lse, leaf_ids, sum_gids, sum_logits_det, sum_valid, lb_buf, la_buf = ctx.saved_tensors
        if d_out is None:
            d_out = torch.zeros_like(out)
        leaf_bias = lb_buf if ctx.has_leaf_bias else None
        leaf_active = la_buf if ctx.has_leaf_active else None
        need_d_lb = ctx.has_leaf_bias and ctx.needs_input_grad[1]
        need_d_sl = ctx.need_d_sum_logits and ctx.needs_input_grad[2]

        # For tiered/SSD-backed stores with LRU eviction, re-resolve the chunk's leaves before backward
        page_view = ctx.page_view
        if ctx.leaf_store is not None:
            active_for_io = None if leaf_bias is not None else leaf_active
            page_view = ctx.leaf_store.resolve(leaf_ids, active=active_for_io, collect_stats=False)

        if ctx.backend == "split_cpu":
            from .backends.cpu_backend import cpu_leaf_worker_bwd
            d_ql, d_lb, d_sl = cpu_leaf_worker_bwd(
                d_out, d_lse, ql, out, lse, page_view, ctx.meta,
                leaf_ids, leaf_active, leaf_bias, sum_gids, sum_logits_det, sum_valid,
                ctx.scale, need_d_lb, need_d_sl, jensen_logits=ctx.jensen_logits,
            )
        elif ctx.backend == "split_cuda":
            from .backends.cuda_backend import cuda_leaf_worker_bwd
            d_ql, d_lb, d_sl = cuda_leaf_worker_bwd(
                d_out, d_lse, ql, out, lse, page_view, ctx.meta,
                leaf_ids, leaf_active, leaf_bias, sum_gids, sum_logits_det, sum_valid,
                ctx.scale, need_d_lb, need_d_sl, jensen_logits=ctx.jensen_logits,
            )
        else:
            d_ql, d_lb, d_sl = _block2_leaf_worker_bwd_ref(
                d_out, d_lse, ql, out, lse, page_view, ctx.meta,
                leaf_ids, leaf_active, leaf_bias, sum_gids, sum_logits_det, sum_valid,
                ctx.scale, need_d_lb, need_d_sl, jensen_logits=ctx.jensen_logits,
            )

        return d_ql, d_lb, d_sl, None, None, None, None, None, None, None, None, None, None, None, None


def _run_block1(
    backend: str,
    qh: torch.Tensor,
    meta: PackedTreeMeta,
    beams: tuple[int, ...],
    scale: float,
    keep_sets: bool,
    budget: RowBudget | None,
    qlogit: torch.Tensor | None,
    jensen_select: bool,
    jensen_logits: bool,
) -> TraversalPlan:
    """Dispatches Block 1 to native CPU/CUDA fast path when eligible, else sublinear PyTorch ref."""
    soft = budget is not None and budget.temp is not None
    # Native C++/CUDA Block 1 + Block 2 handle hard selection, fixed/mass/head budgets,
    # separate qlogit, and jensen_logits training backward natively; only soft_leaf_gate
    # (budget.temp is not None) uses block1_traverse_ref to emit differentiable leaf_bias.
    need_b1_ref = soft

    if backend == "split_cpu" and qh.device.type == "cpu" and not need_b1_ref:
        from .backends.cpu_backend import cpu_traverse
        return cpu_traverse(
            qh, meta, beams, scale, keep_sets=keep_sets, budget=budget,
            qlogit=qlogit, jensen_select=jensen_select, jensen_logits=jensen_logits,
        )
    if backend == "split_cuda" and qh.device.type == "cuda" and not need_b1_ref:
        from .backends.cuda_backend import cuda_traverse, cuda_traverse_fits_smem
        if cuda_traverse_fits_smem(qh.device, meta, beams):
            return cuda_traverse(
                qh, meta, beams, scale, keep_sets=keep_sets, budget=budget,
                qlogit=qlogit, jensen_select=jensen_select, jensen_logits=jensen_logits,
            )
    return block1_traverse_ref(
        qh, meta, beams, scale, keep_sets=keep_sets, budget=budget,
        qlogit=qlogit, jensen_select=jensen_select, jensen_logits=jensen_logits,
    )


def _read_counts(meta: PackedTreeMeta, plan: TraversalPlan) -> torch.Tensor:
    h = plan.leaf_ids.shape[0]
    hidx = torch.arange(h, device=plan.leaf_ids.device)[:, None, None]
    leaf_off = meta.level_offsets[-1]
    cnt = meta.count[hidx, plan.leaf_ids.long() + leaf_off].long()
    if plan.leaf_active is not None:
        cnt = cnt * plan.leaf_active.long()
    return cnt.sum(-1)


def split_tree_attend(
    qh: torch.Tensor,
    tree: GTree,
    beams: tuple[int, ...],
    scale: float | None = None,
    chunk: int | None = None,
    keep_sets: bool = False,
    impl: str = "split_ref",
    budget: RowBudget | None = None,
    info: dict | None = None,
    qlogit: torch.Tensor | None = None,
    jensen_select: bool = False,
    jensen_logits: bool = False,
    vcorr_rank: int = 0,
    vcorr_min_level: int = 1,
    leaf_store: LeafStore | None = None,
    return_lse: bool = False,
    collect_io_stats: bool = False,
):
    """Two-block sublinear tree attention (forward + backward, optional LSE and SSD-ready LeafStore).

    Returns:
      - if return_lse=False: (out [H, C, Dv], scored [H, C], exact [H, C], sets)
      - if return_lse=True:  (out [H, C, Dv], lse [H, C], scored [H, C], exact [H, C], sets)
    """
    if impl not in SPLIT_IMPLS:
        raise ValueError(f"split impl must be one of {SPLIT_IMPLS}, got {impl!r}")
    if qh.shape[0] != tree.n_kv:
        raise ValueError(f"queries for {qh.shape[0]} KV heads on a tree of {tree.n_kv}")
    if qlogit is not None and qlogit.shape != qh.shape:
        raise ValueError(f"qlogit of shape {tuple(qlogit.shape)} for queries of shape {tuple(qh.shape)}")
    if budget is not None and budget.temp is not None and budget.k_real is None:
        raise ValueError("the soft leaves need the head's k_real (RowBudget.temp without k_real)")
    beams = check_beams(tree, tuple(beams))
    scale = qh.shape[-1] ** -0.5 if scale is None else float(scale)
    if chunk is not None and chunk < 1:
        raise ValueError("chunk must be at least 1")

    dv = tree.values.shape[-1]
    if qh.shape[1] == 0:
        zero = qh.new_zeros((qh.shape[0], 0), dtype=torch.long)
        out0 = qh.new_zeros((qh.shape[0], 0, dv), dtype=torch.float32)
        if return_lse:
            return out0, qh.new_zeros((qh.shape[0], 0), dtype=torch.float32), zero, zero, ([] if keep_sets else None)
        return out0, zero, zero, ([] if keep_sets else None)

    meta = pack_tree_meta(tree)
    vc_meta = pack_vcorr_meta(tree, meta, vcorr_rank, vcorr_min_level) if vcorr_rank > 0 else None
    store = ResidentLeafStore(tree) if leaf_store is None else leaf_store
    eff_chunk = 256 if chunk is None else chunk

    # Pick effective backend for device
    backend = impl
    if backend == "split_cpu" and qh.device.type != "cpu":
        backend = "split_ref"
    if backend == "split_cuda" and qh.device.type != "cuda":
        backend = "split_ref"

    outs, lses, scs, exs = [], [], [], []
    sets = None
    ks, exps, tks = [], [], []
    total_io = PageIOStats()

    for s in range(0, qh.shape[1], eff_chunk):
        qc = qh[:, s : s + eff_chunk]
        qlc = qc if qlogit is None else qlogit[:, s : s + eff_chunk]
        bc = None if budget is None else budget.chunk(s, s + eff_chunk)

        # --- Block 1: Tree Traversal ---
        plan = _run_block1(
            backend=backend,
            qh=qc,
            meta=meta,
            beams=beams,
            scale=scale,
            keep_sets=keep_sets,
            budget=bc,
            qlogit=None if qlogit is None else qlc,
            jensen_select=jensen_select,
            jensen_logits=jensen_logits,
        )

        # --- Stage 1.5: LeafStore / PageTable Resolution (SSD-ready) ---
        active_for_io = None if plan.leaf_bias is not None else plan.leaf_active
        page_view = store.resolve(plan.leaf_ids, active=active_for_io, collect_stats=collect_io_stats)
        if collect_io_stats:
            st = page_view.io_stats
            total_io.total_leaf_refs += st.total_leaf_refs
            total_io.unique_leaves += st.unique_leaves
            total_io.cache_hits += st.cache_hits
            total_io.cache_misses += st.cache_misses
            total_io.bytes_logical += st.bytes_logical
            total_io.bytes_unique += st.bytes_unique
            total_io.bytes_ssd_read += st.bytes_ssd_read

        # --- Block 2: Segment / Leaf Worker (Forward + Autograd Backward) ---
        if torch.is_grad_enabled() and (qlc.requires_grad or plan.sum_needs_autograd or (plan.leaf_bias is not None and plan.leaf_bias.requires_grad)):
            o, lse = _SplitLeafWorkerFn.apply(
                qlc,
                plan.leaf_bias,
                plan.sum_logits,
                page_view,
                meta,
                plan.leaf_ids,
                plan.leaf_active,
                plan.sum_gids,
                plan.sum_valid,
                plan.summary_state,
                scale,
                backend,
                plan.sum_needs_autograd,
                store,
                jensen_logits,
            )
        else:
            if backend == "split_cpu":
                from .backends.cpu_backend import cpu_leaf_worker_fwd
                o, lse = cpu_leaf_worker_fwd(
                    qlc, page_view, plan.leaf_ids, plan.leaf_active, plan.leaf_bias, plan.summary_state, scale
                )
            elif backend == "split_cuda":
                from .backends.cuda_backend import cuda_leaf_worker_fwd
                o, lse = cuda_leaf_worker_fwd(
                    qlc, page_view, plan.leaf_ids, plan.leaf_active, plan.leaf_bias, plan.summary_state, scale
                )
            else:
                o, lse = _block2_leaf_worker_fwd_ref(
                    qlc, page_view, plan.leaf_ids, plan.leaf_active, plan.leaf_bias, plan.summary_state, scale
                )

        if vc_meta is not None:
            o = _apply_vcorr_sublinear(
                o,
                lse,
                qlc,
                meta,
                vc_meta,
                plan.sum_gids,
                plan.sum_logits,
                plan.sum_valid,
                scale,
                jensen_logits,
                plan.sum_needs_autograd,
            )

        ex = _read_counts(meta, plan)
        outs.append(o)
        lses.append(lse)
        scs.append(plan.scored)
        exs.append(ex)

        if budget is not None:
            ks.append(plan.leaf_active.sum(-1))
            exps.append(plan.expected)
        if plan.tokens is not None:
            tks.append(plan.tokens)
        if plan.sets is not None:
            sets = plan.sets if sets is None else [torch.cat([a, b], dim=1) for a, b in zip(sets, plan.sets)]

    if info is not None and budget is not None:
        info["k"] = torch.cat(ks, 1) if ks else qh.new_zeros((qh.shape[0], 0), dtype=torch.long)
        info["expected"] = torch.cat(exps, 1) if exps else qh.new_zeros((qh.shape[0], 0), dtype=torch.float32)
    if info is not None and budget is not None and budget.pen_k is not None:
        info["tokens"] = torch.cat(tks, 1) if tks else qh.new_zeros((qh.shape[0], 0), dtype=torch.float32)
    if info is not None and collect_io_stats:
        info["io_stats"] = total_io

    out_all = torch.cat(outs, 1)
    lse_all = torch.cat(lses, 1)
    sc_all = torch.cat(scs, 1)
    ex_all = torch.cat(exs, 1)
    if (not out_all.is_cuda or os.environ.get("GTREE_CHECK_EXACT", "0") == "1") and int(ex_all.min()) == 0:
        raise RuntimeError("a query row reads no exact token: its softmax has no finite logit")
    if return_lse:
        return out_all, lse_all, sc_all, ex_all, sets
    return out_all, sc_all, ex_all, sets
