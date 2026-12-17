"""Experiment G: Tree geometry, query-covariance metric (qcov), wrong-half-space error, and binary vs wide fanout.

Evaluates six static tree builders on held-out real Qwen3-0.6B post-RoPE KV states (N = 8192, leaf = 64):
  1. keys_f2      : HSTA balanced binary bisection along top key PC (Euclidean metric I)
  2. qcov_f2      : HSTA balanced binary bisection in held-out query-covariance metric T = E[qq^T]^{1/2}
  3. qcov_f16     : same leaf partition as qcov_f2, grouped 4 binary levels -> fanout 16
  4. qmean_f2     : HSTA balanced binary bisection along held-out mean query direction q_bar
  5. kmeans_f2    : recursive Euclidean 2-means Voronoi centroid tree (unbalanced leaves)
  6. mips_lift_f2 : Neyshabur-Srebro spherical MIPS lift phi_K(k) = (k, sqrt(M^2 - ||k||^2)) + binary PCA in R^{D+1}

Query statistics (E[qq^T], E[q]) are fit strictly on calibration documents (skip=0) and evaluated on unseen documents
(skip=1). Measures:
  - True within-cluster logit variance Var_A(beta q^T k) vs diagonal variance proxy beta^2 sum_d q_d^2 var_{A,d}
  - Wrong-half-space attention mass and top-64 recall loss at depth 1 (root split) and depths 1..4 vs query angle |cos(q, u)|
  - Leaf size distribution (min / p10 / median / p90 / max / CV) for fixed-size SSD paging & GPU warp balance
  - End-to-end operator accuracy at budgets {512, 1024} and greedy beam=1, with/without Fix A and Fix B
  - A compact real 2D projection snapshot (Layer 12, Head 0) illustrating tokens in the wrong half-space as q changes.

Usage: python paper/experiments/exp_g_geometry.py --N 8192 --tag main
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtree  # noqa: E402
from gtree.attend import GTreeOpts  # noqa: E402
from gtree.tree import GTree, GTreeLevel, _aggregate, _attach_cov, _aggregate_cov, _pad_cov, _pad_level  # noqa: E402
from common import (  # noqa: E402
    Ctx, LayerRunner, MemoryGuard, PAGE, PEAK, RESULTS,
    causal_dense, check_mem, exact_op, fold_rows, free, hsta_beams, hsta_op,
    load_docs, load_model, provenance, save_json, stats,
)

NQ = 256
CH = 64


# ------------------------------------------------------------------------------------------------ custom tree builders


@torch.no_grad()
def _build_from_assignments(K: torch.Tensor, V: torch.Tensor, leaf_ids_per_head: list[list[torch.Tensor]],
                            fanout: int = 2, var: bool = True, vcorr_rank: int = 8) -> tuple[GTree, dict]:
    """Build a valid GTree (leaf layout) from arbitrary per-head leaf member index lists (possibly unbalanced).
    Pads each leaf's token array to max_leaf_size so gtree's exact attend engine runs unmodified on unbalanced trees."""
    h, n, d = K.shape
    dv = V.shape[-1]
    n_leaves = len(leaf_ids_per_head[0])
    sizes = [int(len(idx)) for hl in leaf_ids_per_head for idx in hl]
    max_leaf = max(max(sizes), 1)
    # Build leaf level tensors
    mean_k = torch.zeros(h, n_leaves, d, dtype=torch.float32)
    mean_v = torch.zeros(h, n_leaves, dv, dtype=torch.float32)
    count = torch.zeros(h, n_leaves, dtype=torch.long)
    radius = torch.zeros(h, n_leaves, dtype=torch.float32)
    var_k = torch.zeros(h, n_leaves, d, dtype=torch.float32) if var else None
    tok = torch.full((h, n_leaves, max_leaf), -1, dtype=torch.long)
    cov_c = torch.zeros(h, n_leaves, dv, d, dtype=torch.float32) if vcorr_rank else None
    cov_r = torch.zeros(h, n_leaves, dtype=torch.float32) if vcorr_rank else None
    for hi in range(h):
        for li, idx in enumerate(leaf_ids_per_head[hi]):
            m = int(idx.numel())
            if m == 0:
                continue
            count[hi, li] = m
            tok[hi, li, :m] = idx
            ks = K[hi, idx].float()
            vs = V[hi, idx].float()
            mk = ks.mean(0)
            mv = vs.mean(0)
            mean_k[hi, li] = mk
            mean_v[hi, li] = mv
            dk = ks - mk
            dv_ = vs - mv
            radius[hi, li] = dk.norm(dim=-1).max()
            if var_k is not None:
                var_k[hi, li] = dk.square().mean(0)
            if cov_c is not None:
                cov_c[hi, li] = (dv_.T @ dk) / m
                cov_r[hi, li] = dv_.norm(dim=-1).max()
    cov = (cov_c, cov_r) if vcorr_rank else None
    levels = [GTreeLevel(mean_k=mean_k, mean_v=mean_v, count=count, radius=radius, tok=tok, var_k=var_k)]
    while levels[-1].count.shape[1] > fanout:
        child = _pad_level(levels[-1], fanout)
        j = len(levels) - 1
        parent = _aggregate(child, fanout)
        if cov is not None:
            cov = _pad_cov(cov, child.count.shape[1])
            parent_cov = _aggregate_cov(child, cov, parent, fanout)
            child = _attach_cov(child, cov, j, vcorr_rank, 1, 0)
            cov = parent_cov
        levels[-1] = child
        levels.append(parent)
    if cov is not None:
        levels[-1] = _attach_cov(levels[-1], cov, len(levels) - 1, vcorr_rank, 1, 0)
    tree = GTree(levels=levels, keys=K, values=V, leaf=max_leaf, fanout=fanout, split="custom")
    # Keep unbalanced trees in token layout (tree.order = None); balanced full-leaf trees can use leaf layout,
    # and _gather_chunk handles token layout identically without requiring contiguous fixed-size pages.
    st = torch.tensor(sizes, dtype=torch.float64)
    size_stats = {
        "n_leaves_per_head": n_leaves,
        "min": int(st.min()),
        "p10": float(torch.quantile(st, 0.10)),
        "median": float(st.median()),
        "mean": float(st.mean()),
        "p90": float(torch.quantile(st, 0.90)),
        "max": int(st.max()),
        "std": float(st.std()),
        "cv": float(st.std() / st.mean().clamp_min(1e-9)),
        "empty_leaves": int((st == 0).sum()),
    }
    return tree, size_stats


@torch.no_grad()
def build_kmeans_tree(K: torch.Tensor, V: torch.Tensor, n_leaves: int, iters: int = 8,
                      seed: int = 0) -> tuple[GTree, dict, list[torch.Tensor]]:
    """Recursive Euclidean 2-means Voronoi binary tree (depth = log2(n_leaves)). Returns (tree, leaf_size_stats, root_normals)."""
    h, n, d = K.shape
    depth = int(round(math.log2(n_leaves)))
    gen = torch.Generator().manual_seed(seed)
    all_leaves = []
    root_normals = []
    for hi in range(h):
        X = K[hi].float()
        segs = [torch.arange(n, dtype=torch.long)]
        for lv in range(depth):
            nxt = []
            for seg in segs:
                if seg.numel() <= 1:
                    nxt.append(seg)
                    nxt.append(torch.empty(0, dtype=torch.long))
                    if lv == 0:
                        root_normals.append(torch.zeros(d))
                    continue
                xs = X[seg]
                # k-means++ / farthest-pair init along 2 random seeds for reproducibility
                i0 = int(torch.randint(0, seg.numel(), (1,), generator=gen))
                c0 = xs[i0]
                d0 = (xs - c0).square().sum(-1)
                c1 = xs[int(d0.argmax())]
                for _ in range(iters):
                    d_to_0 = (xs - c0).square().sum(-1)
                    d_to_1 = (xs - c1).square().sum(-1)
                    left = d_to_0 <= d_to_1
                    if left.all() or (~left).all():
                        # Fallback to median along c0 - c1 if degenerate
                        u = c1 - c0
                        proj = xs @ u
                        med = proj.median()
                        left = proj <= med
                    c0 = xs[left].mean(0)
                    c1 = xs[~left].mean(0)
                if lv == 0:
                    u = c1 - c0
                    root_normals.append(u / u.norm().clamp_min(1e-12))
                nxt.append(seg[left])
                nxt.append(seg[~left])
            segs = nxt
        all_leaves.append(segs)
    tree, sz = _build_from_assignments(K, V, all_leaves, fanout=2, var=True, vcorr_rank=8)
    return tree, sz, root_normals


@torch.no_grad()
def build_mips_lift_tree(K: torch.Tensor, V: torch.Tensor, leaf: int = 64,
                         seed: int = 0) -> tuple[GTree, dict, list[torch.Tensor]]:
    """Neyshabur-Srebro spherical MIPS lift phi_K(k) = (k, sqrt(M^2 - ||k||^2)) in R^{D+1}, followed by balanced binary PCA
    bisection in the lifted Euclidean space. Tree routing and summaries use the original keys K and values V."""
    h, n, d = K.shape
    kf = K.float()
    knorm2 = kf.square().sum(-1, keepdim=True)  # [H, N, 1]
    m2 = knorm2.amax(dim=1, keepdim=True) * 1.0001
    extra = (m2 - knorm2).clamp_min(0.0).sqrt()  # [H, N, 1]
    k_lift = torch.cat([kf, extra], dim=-1)  # [H, N, D+1]
    t_lift = gtree.build_tree(k_lift, V, leaf=leaf, fanout=2, seed=seed, var=False, vcorr_rank=0)
    # Extract leaf token assignments from t_lift and compute original-key tree + root normal projected to K-space
    tok = t_lift.levels[0].tok  # [H, L, leaf]
    all_leaves = []
    root_normals = []
    for hi in range(h):
        segs = [tok[hi, li][tok[hi, li] >= 0] for li in range(tok.shape[1])]
        all_leaves.append(segs)
        # Effective root normal in original K space (direction between root children centroids)
        left_ids = torch.cat(segs[: len(segs) // 2])
        right_ids = torch.cat(segs[len(segs) // 2:])
        u = kf[hi, right_ids].mean(0) - kf[hi, left_ids].mean(0)
        root_normals.append(u / u.norm().clamp_min(1e-12))
    # Also compute fraction of lifted top-PC energy lying in the extra norm coordinate!
    lift_extra_frac = []
    for hi in range(h):
        xc = k_lift[hi] - k_lift[hi].mean(0, keepdim=True)
        # Top singular vector
        _, _, vh = torch.linalg.svd(xc, full_matrices=False)
        v0 = vh[0]
        lift_extra_frac.append(float(v0[-1].square()))
    tree, sz = _build_from_assignments(K, V, all_leaves, fanout=2, var=True, vcorr_rank=8)
    sz["extra_dim_top_pc_energy_mean"] = float(sum(lift_extra_frac) / len(lift_extra_frac))
    return tree, sz, root_normals


# ------------------------------------------------------------------------------------------------ diagnostics


@torch.no_grad()
def analyze_tree_geometry(tree: GTree, K: torch.Tensor, qh: torch.Tensor, p_exact: torch.Tensor,
                          scale: float, root_normals: list[torch.Tensor] | None = None) -> dict:
    """Measure:
    1. Expected within-cluster TRUE logit variance Var_A(beta q^T k) vs DIAGONAL variance proxy beta^2 sum_d q_d^2 var_{A,d}
       at the leaf level and at upper levels (2 levels below root).
    2. Wrong-half-space error at the root binary split (and depths 1..4 for F=2 trees):
       - fraction of true attention mass p_exact on the losing side of the centroid split
       - fraction of true top-64 tokens on the losing side
       - binned by query angle |cos(q, u_split)| in 5 bins [0..0.2, 0.2..0.4, 0.4..0.6, 0.6..0.8, 0.8..1.0].
    """
    h, n, d = K.shape
    c = qh.shape[1]
    # 1. Within-cluster logit variance vs diagonal proxy at leaves (level 0) and coarse level (2nd from top)
    leaf_lv = tree.levels[0]
    n_leaves = leaf_lv.count.shape[1]
    # Sample up to 64 query rows per head for exact variance computation (fast & accurate)
    qs = qh[:, :: max(1, c // 64)]  # [H, Cs, D]
    cs = qs.shape[1]
    true_vars, diag_vars = [], []
    # Reconstruct token->leaf mapping from tree.order and tree.levels[0].tok
    # Note: tree is in leaf layout, so tree.keys[hi, row] is token tree.order[hi, row]!
    for hi in range(h):
        # Use leaf-ordered keys directly
        tok = leaf_lv.tok[hi]  # [L, max_leaf] row indices in tree.keys
        valid = tok >= 0
        cnt = valid.sum(-1).float().clamp_min(1.0)  # [L]
        # Compute logits for all rows of leaf-ordered keys: [Cs, N]
        k_leaf = tree.keys[hi].float()  # [N, D]
        logits_all = (qs[hi].float() @ k_leaf.T) * scale  # [Cs, N]
        # Gather per leaf: [Cs, L, max_leaf]
        idx_safe = tok.clamp_min(0)
        lg = logits_all[:, idx_safe]  # [Cs, L, max_leaf]
        vm = valid[None, :, :].float()  # [1, L, max_leaf]
        lmean = (lg * vm).sum(-1, keepdim=True) / cnt[None, :, None]
        lvar = ((lg - lmean).square() * vm).sum(-1) / cnt[None, :]  # [Cs, L]
        # Weight by leaf count / N
        w = (valid.sum(-1).float() / n)[None, :]  # [1, L]
        true_vars.append((lvar * w).sum(-1))  # [Cs]
        # Diagonal proxy: beta^2 sum_d q_d^2 var_{A,d}
        if leaf_lv.var_k is not None:
            dvar = (scale ** 2) * (qs[hi].float().square() @ leaf_lv.var_k[hi].float().T)  # [Cs, L]
            diag_vars.append((dvar * w).sum(-1))
    tv = torch.cat(true_vars)
    dv_ = torch.cat(diag_vars) if diag_vars else torch.zeros_like(tv)

    # 2. Wrong-half-space analysis (only meaningful when top level has 2 children, i.e., binary tree F=2)
    whs = {}
    top = tree.levels[-1]
    if top.count.shape[1] == 2:
        # Build token membership masks for root's left (0) and right (1) children in ORIGINAL token indices
        # Because tree is in leaf layout, leaves 0..L/2-1 belong to child 0, leaves L/2..L-1 belong to child 1!
        half = n_leaves // 2
        whs_mass_all, whs_top64_all, cos_all = [], [], []
        # Also track depth 1..4 greedy single-path wrong-half-space mass (cumulative mass lost by beam=1)
        depth_lost = {dd: [] for dd in range(1, min(5, tree.depth + 1))}
        for hi in range(h):
            # Original token ids of every leaf
            tok = leaf_lv.tok[hi]  # [L, max_leaf]
            order = tree.order[hi] if tree.order is not None else None
            left_rows = tok[:half][tok[:half] >= 0]
            left_orig = order[left_rows] if order is not None else left_rows
            left_mask = torch.zeros(n, dtype=torch.bool)
            left_mask[left_orig] = True

            # Root summary logits: [C, 2]
            s_top = (qh[hi].float() @ top.mean_k[hi].float().T) * scale + top.count[hi].clamp_min(1).float().log()[None, :]
            pick_left = s_top[:, 0] >= s_top[:, 1]  # [C]
            # True mass in left and right halves: p_exact[hi] is [C, N] in ORIGINAL token order!
            m_left = p_exact[hi][:, left_mask].sum(-1)  # [C]
            m_right = 1.0 - m_left
            lose_mass = torch.where(pick_left, m_right, m_left)  # [C]
            whs_mass_all.append(lose_mass)

            # Top-64 exact tokens lying in the losing half-space
            top64_idx = p_exact[hi].topk(64, dim=-1).indices  # [C, 64]
            top64_in_left = left_mask[top64_idx]  # [C, 64]
            top64_in_lose = torch.where(pick_left[:, None], ~top64_in_left, top64_in_left)
            whs_top64_all.append(top64_in_lose.float().mean(-1))

            # Alignment |cos(q, u_split)| where u_split = normalized (mu_1 - mu_0) or provided root normal
            if root_normals is not None:
                u = root_normals[hi].float()
            else:
                u = top.mean_k[hi, 1].float() - top.mean_k[hi, 0].float()
                u = u / u.norm().clamp_min(1e-12)
            qn = qh[hi].float() / qh[hi].float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cos_all.append((qn @ u).abs())

            # Greedy beam=1 descent down depths 1..4
            cur = torch.zeros(c, dtype=torch.long)  # node index at current level
            for dd in range(1, min(5, tree.depth + 1)):
                lv_idx = tree.depth - dd
                lv = tree.levels[lv_idx]
                if dd == 1:
                    cands = torch.arange(2)[None, :].expand(c, 2)
                else:
                    cands = torch.stack([cur * 2, cur * 2 + 1], dim=-1)  # [C, 2]
                mk = lv.mean_k[hi][cands]  # [C, 2, D]
                lc = lv.count[hi][cands].clamp_min(1).float().log()  # [C, 2]
                sc = (qh[hi].float()[:, None, :] * mk).sum(-1) * scale + lc
                best = sc.argmax(-1)  # [C]
                cur = cands[torch.arange(c), best]
                # Mass retained inside subtree cur: leaves [cur * span, (cur+1) * span)
                span = n_leaves // lv.count.shape[1]
                # Compute per unique node in cur
                kept_mass = torch.zeros(c, dtype=torch.float64)
                for node_id in cur.unique().tolist():
                    rows_n = tok[node_id * span: (node_id + 1) * span]
                    rows_n = rows_n[rows_n >= 0]
                    orig_n = order[rows_n] if order is not None else rows_n
                    qmask = cur == node_id
                    kept_mass[qmask] = p_exact[hi][qmask][:, orig_n].sum(-1)
                depth_lost[dd].append(1.0 - kept_mass)

        wm = torch.cat(whs_mass_all)
        wt = torch.cat(whs_top64_all)
        ca = torch.cat(cos_all)
        # Bin by |cos(q, u)| into 5 bins (equivalently angle 90..78, 78..66, 66..53, 53..37, 37..0 deg)
        edges = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.01]
        bins = []
        for lo, hi_ in zip(edges[:-1], edges[1:]):
            sel = (ca >= lo) & (ca < hi_)
            if sel.any():
                bins.append({
                    "cos_lo": lo, "cos_hi": min(hi_, 1.0),
                    "n": int(sel.sum()),
                    "frac": float(sel.float().mean()),
                    "whs_mass_mean": float(wm[sel].mean()),
                    "whs_mass_median": float(wm[sel].median()),
                    "whs_top64_mean": float(wt[sel].mean()),
                })
        whs = {
            "root_whs_mass": stats(wm),
            "root_whs_top64": stats(wt),
            "abs_cos_q_u": stats(ca),
            "by_alignment_bin": bins,
            "greedy_beam1_lost_mass_by_depth": {
                str(dd): {"mean": float(torch.cat(v).mean()), "median": float(torch.cat(v).median())}
                for dd, v in depth_lost.items()
            },
        }
    return {
        "leaf_true_logit_var_mean": float(tv.mean()),
        "leaf_true_logit_var_median": float(tv.median()),
        "leaf_diag_logit_var_mean": float(dv_.mean()),
        "leaf_diag_logit_var_median": float(dv_.median()),
        "true_to_diag_var_ratio_median": float((tv / dv_.clamp_min(1e-12)).median()),
        "wrong_halfspace": whs,
    }


@torch.no_grad()
def extract_2d_snapshot(K: torch.Tensor, qh: torch.Tensor, p_exact: torch.Tensor, scale: float,
                        M_head: torch.Tensor, keys_tree: GTree, qcov_tree: GTree, head: int = 0) -> dict:
    """Extract a compact 2D projection (top-2 eigenvectors of M_head^{1/2} Cov(K) M_head^{1/2}, mapped back to key space)
    for one real layer/head, showing 2 real queries q1, q2 with high angular separation, the static binary root split
    boundaries (keys vs qcov), and the real top-attention tokens falling into the wrong half-space!"""
    kf = K[head].float()  # [N, D]
    n = kf.shape[0]
    mu = kf.mean(0, keepdim=True)
    kc = kf - mu
    # Top-2 eigenvectors of M_head (the 2D subspace carrying the largest query energy)
    m = 0.5 * (M_head + M_head.T).double()
    evals, evecs = torch.linalg.eigh(m)
    e1 = evecs[:, -1].float()  # top query direction
    e2 = evecs[:, -2].float()  # 2nd query direction
    B = torch.stack([e1, e2], dim=-1)  # [D, 2]
    xy = (kc @ B)  # [N, 2]
    # Root split membership (left=0, right=1) for keys_tree and qcov_tree
    def root_side(tree):
        half = tree.levels[0].count.shape[1] // 2
        tok = tree.levels[0].tok[head]
        left_rows = tok[:half][tok[:half] >= 0]
        left_orig = tree.order[head][left_rows]
        side = torch.ones(n, dtype=torch.long)
        side[left_orig] = 0
        return side

    side_keys = root_side(keys_tree)
    side_qcov = root_side(qcov_tree)

    # Pick two real queries q1, q2 with strong projection onto (e1, e2) and distinct directions in the 2D plane:
    # q1 aligned with e1 (low wrong-half-space), q2 rotated toward e2 (high wrong-half-space on keys split!)
    q2d = qh[head].float() @ B  # [C, 2]
    q2d_n = q2d / q2d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    # Require non-trivial energy in (e1, e2)
    e_frac = q2d.square().sum(-1) / qh[head].float().square().sum(-1).clamp_min(1e-12)
    good = e_frac > torch.quantile(e_frac, 0.5)
    # Compute root wrong-half-space mass for each query on keys_tree
    top_k = keys_tree.levels[-1]
    s_top_k = (qh[head].float() @ top_k.mean_k[head].float().T) * scale + top_k.count[head].float().log()[None, :]
    pick_l_k = s_top_k[:, 0] >= s_top_k[:, 1]
    m_l_k = p_exact[head][:, side_keys == 0].sum(-1)
    whs_k = torch.where(pick_l_k, 1.0 - m_l_k, m_l_k)

    # q1: aligned with keys split (small whs_k, strong e1); q2: oblique query (large whs_k, large angle to q1)
    cand1 = torch.where(good & (whs_k < 0.15))[0]
    i1 = int(cand1[q2d_n[cand1, 0].abs().argmax()]) if cand1.numel() > 0 else int(whs_k.argmin())
    cos_12 = (q2d_n @ q2d_n[i1]).abs()
    score2 = whs_k.float() * (1.0 - cos_12) * good.float()
    i2 = int(score2.argmax())

    # Subsample 800 background keys deterministically + always include top-40 attention tokens of q1 and q2
    top1 = p_exact[head, i1].topk(40).indices
    top2 = p_exact[head, i2].topk(40).indices
    bg = torch.linspace(0, n - 1, 800).long()

    def q_info(idx, top_idx):
        s_k = (qh[head, idx].float() @ keys_tree.levels[-1].mean_k[head].float().T) * scale
        win_k = int(s_k.argmax())
        s_q = (qh[head, idx].float() @ qcov_tree.levels[-1].mean_k[head].float().T) * scale
        win_q = int(s_q.argmax())
        return {
            "row": int(idx),
            "q_2d": q2d[idx].tolist(),
            "keys_win_side": win_k,
            "keys_whs_mass": float(p_exact[head, idx, side_keys != win_k].sum()),
            "qcov_win_side": win_q,
            "qcov_whs_mass": float(p_exact[head, idx, side_qcov != win_q].sum()),
            "top40_xy": xy[top_idx].tolist(),
            "top40_p": p_exact[head, idx, top_idx].tolist(),
            "top40_side_keys": side_keys[top_idx].tolist(),
            "top40_side_qcov": side_qcov[top_idx].tolist(),
        }

    return {
        "head": head,
        "eig_top2_energy_frac": float((evals[-1] + evals[-2]) / evals.clamp_min(0).sum()),
        "bg_xy": xy[bg].tolist(),
        "bg_side_keys": side_keys[bg].tolist(),
        "bg_side_qcov": side_qcov[bg].tolist(),
        "keys_centroids_2d": ((keys_tree.levels[-1].mean_k[head].float() - mu) @ B).tolist(),
        "qcov_centroids_2d": ((qcov_tree.levels[-1].mean_k[head].float() - mu) @ B).tolist(),
        "q1": q_info(i1, top1),
        "q2": q_info(i2, top2),
    }


# ------------------------------------------------------------------------------------------------ main


@torch.no_grad()
def collect_qstats(runner, docs, layers):
    """Collect per-layer, per-KV-head mean query and second moment E[q q^T] on calibration docs."""
    sums = {}
    sq = {}
    cnt = {}
    for d in docs:
        n = len(d["ids"])
        def fn(li, q, k, v, scale):
            o = causal_dense(q, k, v, scale)
            if li in layers:
                # Use all positions from 512 onward so calibration covers broad query distribution
                qf = fold_rows(q[:, :, 512:].float().cpu(), k.shape[1])  # [H, R, D]
                s1 = qf.sum(1).double()
                s2 = torch.einsum("hrd,hre->hde", qf.double(), qf.double())
                if li not in sums:
                    sums[li], sq[li], cnt[li] = s1, s2, qf.shape[1]
                else:
                    sums[li] += s1
                    sq[li] += s2
                    cnt[li] += qf.shape[1]
            return o
        h = runner.embed(d["ids"])
        pe = runner.rope(h, 0)
        for li in range(runner.n_layers):
            h = runner.layer(li, h, pe, fn)
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            check_mem(f"cal layer {li}")
            if li == max(layers):
                break
        del h, pe
        free()
    return {li: {"mean": (sums[li] / cnt[li]).float(), "second": (sq[li] / cnt[li]).float(), "rows": cnt[li]}
            for li in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 27])
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    layers = set(args.layers)
    t_all = time.perf_counter()

    tok, model = load_model()
    runner = LayerRunner(model)

    # Calibration docs (skip=0: 1 legal + 1 code) -> strictly disjoint from test docs (skip=1: 1 legal + 1 code)
    cal_docs = load_docs(tok, "legal", 1, args.N + NQ, skip=0) + load_docs(tok, "code", 1, args.N + NQ, skip=0)
    test_docs = load_docs(tok, "legal", 1, args.N + NQ, skip=1) + load_docs(tok, "code", 1, args.N + NQ, skip=1)

    print("[G] Collecting held-out calibration qstats on 2 docs...", flush=True)
    qstats = collect_qstats(runner, cal_docs, layers)
    print(f"[G] qstats collected ({sum(v['rows'] for v in qstats.values())} total rows), mem {check_mem():.2f} GB", flush=True)

    BUILDERS = ["keys_f2", "qcov_f2", "qcov_f16", "qmean_f2", "kmeans_f2", "mips_lift_f2"]
    agg_op = {nm: {b: {"err": [], "dlz": [], "mass": [], "exact": [], "scored": []}
                   for b in (["beam1"] + [str(x) for x in args.budgets] + [f"{x}+A" for x in args.budgets] + [f"{x}+AB8" for x in args.budgets] + [f"{x}+B8" for x in args.budgets])}
              for nm in BUILDERS}
    agg_geom = {nm: [] for nm in BUILDERS}
    agg_leaf_sz = {nm: [] for nm in BUILDERS}
    snapshot_2d = None

    for d in test_docs:
        n = len(d["ids"])
        print(f"[G] Evaluating held-out {d['domain']}/{d['id']} (N={args.N})", flush=True)
        cap = {}

        def fn(li, q, k, v, scale):
            o = causal_dense(q, k, v, scale)
            if li in layers:
                cap["q"] = q[0, :, n - NQ:].float().cpu()
                cap["k"] = k[0, :, : n - NQ].float().cpu()
                cap["v"] = v[0, :, : n - NQ].float().cpu()
                cap["scale"] = scale
            return o

        h = runner.embed(d["ids"])
        pe = runner.rope(h, 0)
        for li in range(runner.n_layers):
            h = runner.layer(li, h, pe, fn)
            check_mem(f"test layer {li}")
            if li in layers:
                torch.mps.synchronize()
                t0 = time.perf_counter()
                q, K, V, sc = cap["q"], cap["k"], cap["v"], cap["scale"]
                cap.clear()
                qh = fold_rows(q[None], K.shape[0])  # [8, 512, 128]
                # Exact reference in float64 (chunked)
                k64 = Ctx(K=K.double(), V=V.double(), scale=sc)
                ref_os, ref_ls, ps = [], [], []
                for s in range(0, qh.shape[1], CH):
                    ro, rl, p = exact_op(qh[:, s: s + CH].double(), k64, torch.float64, return_p=True)
                    ref_os.append(ro)
                    ref_ls.append(rl)
                    ps.append(p)
                ref_o = torch.cat(ref_os, dim=1)
                ref_l = torch.cat(ref_ls, dim=1)
                p_exact = torch.cat(ps, dim=1)
                del ref_os, ref_ls, ps, k64

                # Build all 6 trees on the EXACT SAME K, V
                t_keys_f2 = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="keys", var=True, vcorr_rank=8))
                t_qcov_f2 = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="qcov", qstats=qstats[li], var=True, vcorr_rank=8))
                t_qcov_f16 = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=16, split="qcov", qstats=qstats[li], var=True, vcorr_rank=8))
                t_qmean_f2 = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="qmean", qstats=qstats[li], var=True, vcorr_rank=8))
                t_kmeans_f2, sz_km, rn_km = build_kmeans_tree(K, V, n_leaves=args.N // PAGE, iters=8, seed=0)
                t_mips_f2, sz_mips, rn_mips = build_mips_lift_tree(K, V, leaf=PAGE, seed=0)

                def bal_sz(t):
                    cnt = t.levels[0].count.float()
                    return {"n_leaves_per_head": int(cnt.shape[1]), "min": int(cnt.min()), "p10": float(torch.quantile(cnt, 0.1)),
                            "median": float(cnt.median()), "mean": float(cnt.mean()), "p90": float(torch.quantile(cnt, 0.9)),
                            "max": int(cnt.max()), "std": float(cnt.std()), "cv": float(cnt.std() / cnt.mean()), "empty_leaves": int((cnt == 0).sum())}

                trees = [
                    ("keys_f2", t_keys_f2, bal_sz(t_keys_f2), None),
                    ("qcov_f2", t_qcov_f2, bal_sz(t_qcov_f2), None),
                    ("qcov_f16", t_qcov_f16, bal_sz(t_qcov_f16), None),
                    ("qmean_f2", t_qmean_f2, bal_sz(t_qmean_f2), None),
                    ("kmeans_f2", t_kmeans_f2, sz_km, rn_km),
                    ("mips_lift_f2", t_mips_f2, sz_mips, rn_mips),
                ]

                if snapshot_2d is None and d["domain"] == "legal" and li == 12:
                    snapshot_2d = extract_2d_snapshot(K, qh, p_exact, sc, qstats[li]["second"][0],
                                                      t_keys_f2, t_qcov_f2, head=0)
                    snapshot_2d["layer"] = li
                    snapshot_2d["domain"] = d["domain"]

                for nm, tr, sz, rns in trees:
                    agg_leaf_sz[nm].append({"domain": d["domain"], "layer": li, **sz})
                    gstat = analyze_tree_geometry(tr, K, qh, p_exact, sc, rns)
                    agg_geom[nm].append({"domain": d["domain"], "layer": li, **gstat})

                    # Evaluate operator accuracy: greedy beam=1, and budgets {512, 1024} x {mean, +A, +B8, +AB8}
                    configs = [("beam1", tuple([1] * tr.depth), None)]
                    for b in args.budgets:
                        bm = hsta_beams(tr, b)
                        configs.append((str(b), bm, None))
                        configs.append((f"{b}+A", bm, GTreeOpts(jensen_logits=True, jensen_select=False)))
                        configs.append((f"{b}+B8", bm, GTreeOpts(jensen_logits=False, jensen_select=False, vcorr_rank=8)))
                        configs.append((f"{b}+AB8", bm, GTreeOpts(jensen_logits=True, jensen_select=False, vcorr_rank=8)))
                    for cname, bm, opts in configs:
                        # Run in chunks of CH=64
                        for s in range(0, qh.shape[1], CH):
                            qc = qh[:, s: s + CH].contiguous()
                            r = hsta_op(qc, tr, sc, bm, opts, want_mask=True)
                            ro = ref_o[:, s: s + CH]
                            rl = ref_l[:, s: s + CH]
                            pe_c = p_exact[:, s: s + CH]
                            err = (r.out.double() - ro).norm(dim=-1) / ro.norm(dim=-1).clamp_min(1e-30)
                            a = agg_op[nm][cname]
                            a["err"].append(err.flatten())
                            a["dlz"].append((r.lse.double() - rl).flatten())
                            a["mass"].append((pe_c * r.mask).sum(-1).flatten())
                            a["exact"].append(r.exact.double().flatten())
                            a["scored"].append(torch.full((err.numel(),), r.scored, dtype=torch.float64))

                del q, K, V, qh, ref_o, ref_l, p_exact, trees, t_keys_f2, t_qcov_f2, t_qcov_f16, t_qmean_f2, t_kmeans_f2, t_mips_f2
                free()
                print(f"  layer {li} done in {time.perf_counter() - t0:.1f}s, mem {check_mem():.2f} GB", flush=True)
            if li == max(layers):
                break
        del h, pe
        free()

    # Summarize results cleanly
    summary_op = {}
    for nm in BUILDERS:
        summary_op[nm] = {}
        for cname, a in agg_op[nm].items():
            summary_op[nm][cname] = {
                "err": stats(torch.cat(a["err"])),
                "dlz": stats(torch.cat(a["dlz"])),
                "mass": stats(torch.cat(a["mass"])),
                "exact_mean": float(torch.cat(a["exact"]).mean()),
                "scored_mean": float(torch.cat(a["scored"]).mean()),
            }

    summary_geom = {}
    for nm in BUILDERS:
        gs = agg_geom[nm]
        sg = {
            "leaf_true_logit_var_mean": float(sum(x["leaf_true_logit_var_mean"] for x in gs) / len(gs)),
            "leaf_diag_logit_var_mean": float(sum(x["leaf_diag_logit_var_mean"] for x in gs) / len(gs)),
            "true_to_diag_var_ratio_mean": float(sum(x["true_to_diag_var_ratio_median"] for x in gs) / len(gs)),
            "leaf_size_max_overall": max(x["max"] for x in agg_leaf_sz[nm]),
            "leaf_size_min_overall": min(x["min"] for x in agg_leaf_sz[nm]),
            "leaf_size_cv_mean": float(sum(x["cv"] for x in agg_leaf_sz[nm]) / len(agg_leaf_sz[nm])),
            "empty_leaves_total": sum(x["empty_leaves"] for x in agg_leaf_sz[nm]),
        }
        if "extra_dim_top_pc_energy_mean" in agg_leaf_sz[nm][0]:
            sg["extra_dim_top_pc_energy_mean"] = float(
                sum(x["extra_dim_top_pc_energy_mean"] for x in agg_leaf_sz[nm]) / len(agg_leaf_sz[nm])
            )
        if gs[0]["wrong_halfspace"]:
            sg["root_whs_mass_mean"] = float(sum(x["wrong_halfspace"]["root_whs_mass"]["mean"] for x in gs) / len(gs))
            sg["root_whs_mass_median"] = float(sum(x["wrong_halfspace"]["root_whs_mass"]["median"] for x in gs) / len(gs))
            sg["root_whs_top64_mean"] = float(sum(x["wrong_halfspace"]["root_whs_top64"]["mean"] for x in gs) / len(gs))
            sg["abs_cos_q_u_mean"] = float(sum(x["wrong_halfspace"]["abs_cos_q_u"]["mean"] for x in gs) / len(gs))
            sg["abs_cos_q_u_median"] = float(sum(x["wrong_halfspace"]["abs_cos_q_u"]["median"] for x in gs) / len(gs))
            # Aggregate alignment bins across layers/docs weighted by n
            bin_acc = {}
            for x in gs:
                for b in x["wrong_halfspace"]["by_alignment_bin"]:
                    k = (b["cos_lo"], b["cos_hi"])
                    e = bin_acc.setdefault(k, {"n": 0, "wm": 0.0, "wt": 0.0})
                    e["n"] += b["n"]
                    e["wm"] += b["whs_mass_mean"] * b["n"]
                    e["wt"] += b["whs_top64_mean"] * b["n"]
            tot_n = sum(v["n"] for v in bin_acc.values())
            sg["by_alignment_bin"] = [
                {"cos_lo": k[0], "cos_hi": k[1], "n": v["n"], "frac": v["n"] / max(tot_n, 1),
                 "whs_mass_mean": v["wm"] / v["n"], "whs_top64_mean": v["wt"] / v["n"]}
                for k, v in sorted(bin_acc.items())
            ]
            # Greedy beam=1 cumulative lost mass by depth
            sg["greedy_beam1_lost_mass_by_depth"] = {
                dd: float(sum(x["wrong_halfspace"]["greedy_beam1_lost_mass_by_depth"][dd]["mean"] for x in gs) / len(gs))
                for dd in gs[0]["wrong_halfspace"]["greedy_beam1_lost_mass_by_depth"]
            }
        summary_geom[nm] = sg

    out = {
        "provenance": provenance(
            experiment="G: Tree geometry, held-out qcov metric, wrong-half-space error, kmeans/MIPS-lift, binary vs F=16",
            N=args.N, layers=sorted(layers), budgets=args.budgets, leaf=PAGE,
            calibration_docs=[f"{d['domain']}/{d['id']}" for d in cal_docs],
            test_docs=[f"{d['domain']}/{d['id']}" for d in test_docs],
        ),
        "builders": BUILDERS,
        "summary_geometry": summary_geom,
        "summary_operator": summary_op,
        "per_layer_geometry": agg_geom,
        "per_layer_leaf_sizes": agg_leaf_sz,
        "snapshot_2d": snapshot_2d,
        "wall_clock_s": time.perf_counter() - t_all,
        "peak_mem_gb": PEAK["gb"],
    }
    out_path = os.path.join(RESULTS, f"exp_g_geometry_{args.tag}.json")
    save_json(out_path, out)
    print(f"[G] Done in {out['wall_clock_s']:.1f}s, peak {PEAK['gb']:.2f} GB -> {out_path}")


if __name__ == "__main__":
    main()
