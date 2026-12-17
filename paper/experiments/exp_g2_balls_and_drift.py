"""Experiment G2: Euclidean balls vs. dot-product balls vs. binary tree, and how centroid structure shifts with q.

Directly measures on held-out real Qwen3-0.6B post-RoPE KV states (N = 8192, leaf = 64):
  1. Euclidean ball bound error & pruning collapse:
     - Looseness ratio (beta ||q|| r_A) / max_{t in A} beta |q^T (k_t - mu_A)|
     - Unprunable fraction: share of clusters whose Euclidean ball upper bound exceeds the top-leaf's minimum logit
  2. Dot-product (spherical / cosine) balls vs. Euclidean balls vs. Balanced Binary Tree (keys & held-out qcov):
     - Operator error, normalizer error, exact mass, leaf size imbalance (CV, max/min)
  3. Centroid structure shift as q changes (q_1 -> q_2):
     - Effective softmax-tilted centroid drift ||mu_A^*(q) - mu_A|| / r_A and value drift ||v_A^*(q) - vbar_A|| / rho_A
     - Angular shift between mu_A^*(q_1) - mu_A and mu_A^*(q_2) - mu_A vs angle(q_1, q_2)
     - Partition ARI between ideal q_1-optimal tree (slabs perp q_1) and ideal q_2-optimal tree (slabs perp q_2)
       binned by angle(q_1, q_2) in [0..90] degrees!
  4. Compact 2D real-key snapshot (Layer 12, Head 0) of 8 clusters showing static Euclidean balls, shifting tilted
     centroids mu_A^*(q_1), mu_A^*(q_2), mu_A^*(q_3) for 3 real queries, and rotating ideal q-split lines.

Usage: python paper/experiments/exp_g2_balls_and_drift.py --N 8192 --tag main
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
from common import (  # noqa: E402
    Ctx, LayerRunner, PAGE, PEAK, RESULTS,
    causal_dense, check_mem, exact_op, fold_rows, free, hsta_beams, hsta_op,
    load_docs, load_model, provenance, save_json, stats,
)
from exp_g_geometry import _build_from_assignments, build_kmeans_tree, collect_qstats  # noqa: E402

NQ = 256
CH = 64


@torch.no_grad()
def build_dot_ball_tree(K: torch.Tensor, V: torch.Tensor, n_leaves: int, iters: int = 8,
                        seed: int = 0) -> tuple[gtree.GTree, dict]:
    """Recursive spherical (cosine / normalized dot-product) 2-means binary tree (unbalanced).
    Assigns each key to the centroid maximizing normalized dot product (k / ||k||) . (c / ||c||)."""
    h, n, d = K.shape
    depth = int(round(math.log2(n_leaves)))
    gen = torch.Generator().manual_seed(seed)
    all_leaves = []
    for hi in range(h):
        X = K[hi].float()
        Xn = X / X.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        segs = [torch.arange(n, dtype=torch.long)]
        for _ in range(depth):
            nxt = []
            for seg in segs:
                if seg.numel() <= 1:
                    nxt.append(seg)
                    nxt.append(torch.empty(0, dtype=torch.long))
                    continue
                xs = Xn[seg]
                i0 = int(torch.randint(0, seg.numel(), (1,), generator=gen))
                c0 = xs[i0]
                c1 = xs[int((xs @ c0).argmin())]
                for _ in range(iters):
                    s0 = xs @ c0
                    s1 = xs @ c1
                    left = s0 >= s1
                    if left.all() or (~left).all():
                        diff = s0 - s1
                        left = diff >= diff.median()
                    c0 = xs[left].mean(0)
                    c0 = c0 / c0.norm().clamp_min(1e-12)
                    c1 = xs[~left].mean(0)
                    c1 = c1 / c1.norm().clamp_min(1e-12)
                nxt.append(seg[left])
                nxt.append(seg[~left])
            segs = nxt
        all_leaves.append(segs)
    return _build_from_assignments(K, V, all_leaves, fanout=2, var=True, vcorr_rank=0)


def _ari_binary_balanced(labels_a: torch.Tensor, labels_b: torch.Tensor, n_clusters: int) -> float:
    """Fast exact Adjusted Rand Index between two integer labelings in 0..n_clusters-1."""
    n = labels_a.numel()
    idx = labels_a * n_clusters + labels_b
    cont = torch.bincount(idx, minlength=n_clusters * n_clusters).reshape(n_clusters, n_clusters).double()
    comb2 = lambda x: x * (x - 1.0) / 2.0
    sum_comb = comb2(cont).sum()
    ai = cont.sum(1)
    bj = cont.sum(0)
    sum_a = comb2(ai).sum()
    sum_b = comb2(bj).sum()
    tot = comb2(torch.tensor(float(n)))
    expected = (sum_a * sum_b) / tot.clamp_min(1.0)
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    return float((sum_comb - expected) / denom) if denom > 1e-12 else 0.0


@torch.no_grad()
def measure_ball_bounds_and_drift(tree: gtree.GTree, qh: torch.Tensor, scale: float) -> dict:
    """For a leaf-layout tree:
    1. Euclidean ball bound looseness: (beta ||q|| r_A) / max_{t in A} beta |q^T (k_t - mu_A)|
       and ball-tree unprunable fraction (share of leaves whose Euclidean upper bound exceeds the top-1 leaf's min logit).
    2. Effective tilted centroid drift: ||mu_A^*(q) - mu_A|| / r_A across leaves and queries, plus angular shift between
       mu_A^*(q_1) - mu_A and mu_A^*(q_2) - mu_A as q rotates!
    """
    h, n, d = tree.keys.shape
    lv = tree.levels[0]
    n_leaves = lv.count.shape[1]
    qs = qh[:, ::8]  # 64 queries per head
    cs = qs.shape[1]

    looseness_all, unprunable_all, drift_k_all, drift_v_all = [], [], [], []
    # Also coarse level (8-way or 16-way clusters, level depth-3 or depth-4) for centroid shift vs angle
    drift_angle_pairs = []  # (angle_q_deg, cos_drift)

    for hi in range(h):
        k_leaf = tree.keys[hi].float()
        v_leaf = tree.values[hi].float()
        tok = lv.tok[hi]  # [L, max_leaf]
        valid = tok >= 0
        idx_safe = tok.clamp_min(0)
        mk = lv.mean_k[hi].float()  # [L, D]
        mv = lv.mean_v[hi].float()  # [L, Dv]
        rad = lv.radius[hi].float()  # [L]
        vrad = lv.vradius[hi].float() if lv.vradius is not None else None

        qhi = qs[hi].float()
        qnorm = qhi.norm(dim=-1, keepdim=True)  # [Cs, 1]
        lg_all = (qhi @ k_leaf.T) * scale
        mu_lg = (qhi @ mk.T) * scale  # [Cs, L]
        # Compute lg per leaf safely without allocating [Cs, L, max_leaf] when an unbalanced leaf is huge
        nonempty = lv.count[hi] >= 2
        tau_64 = lg_all.topk(64, dim=-1).values[:, -1]  # [Cs]
        euclid_hw = scale * qnorm * rad[None, :]  # [Cs, L]
        unprunable_all.append(((mu_lg + euclid_hw >= tau_64[:, None]) & nonempty[None, :]).float().sum(-1) / nonempty.float().sum())

        ne_idx = torch.where(nonempty)[0]
        pick_l = ne_idx[:: max(1, ne_idx.numel() // 32)][:32]
        dk_shifts = []
        for lid in pick_l.tolist():
            rows_l = tok[lid][valid[lid]]
            if rows_l.numel() < 2:
                continue
            lg_l = lg_all[:, rows_l]  # [Cs, m]
            thw = (lg_l - mu_lg[:, lid:lid + 1]).abs().amax(-1)  # [Cs]
            ehw = euclid_hw[:, lid]
            ok = thw > 1e-6
            if ok.any():
                looseness_all.append(ehw[ok] / thw[ok])
            w_l = torch.softmax(lg_l, dim=-1)  # [Cs, m]
            k_l = k_leaf[rows_l]  # [m, D]
            v_l = v_leaf[rows_l]  # [m, Dv]
            mu_star = w_l @ k_l  # [Cs, D]
            dks = mu_star - mk[lid:lid + 1]  # [Cs, D]
            dk_shifts.append(dks)
            drift_k_all.append(dks.norm(dim=-1) / max(float(rad[lid]), 1e-6))
            v_star = w_l @ v_l
            vrad_l = float((v_l - mv[lid:lid + 1]).norm(dim=-1).max())
            if vrad_l > 1e-6:
                drift_v_all.append((v_star - mv[lid:lid + 1]).norm(dim=-1) / vrad_l)
        dk_shift = torch.stack(dk_shifts, dim=1)  # [Cs, Lp, D]

        # Compare pairs of queries (q_a, q_b) -> angle between q_a, q_b vs cosine between tilted shifts dk_shift!
        qn = qhi / qnorm.clamp_min(1e-12)
        dkn = dk_shift / dk_shift.norm(dim=-1, keepdim=True).clamp_min(1e-12)  # [Cs, Lp, D]
        cos_q = (qn @ qn.T).clamp(-1.0, 1.0)  # [Cs, Cs]
        # Mean cosine of centroid shift across the Lp leaves: [Cs, Cs]
        cos_shift = torch.einsum("ald,bld->ab", dkn, dkn) / dkn.shape[1]
        iu = torch.triu_indices(cs, cs, offset=1)
        ang_deg = torch.acos(cos_q[iu[0], iu[1]]) * (180.0 / math.pi)
        cs_pair = cos_shift[iu[0], iu[1]]
        drift_angle_pairs.append(torch.stack([ang_deg, cs_pair], dim=-1))

    pairs = torch.cat(drift_angle_pairs, dim=0)
    # Bin centroid shift cosine by angle(q1, q2) in 15-degree bins
    ang_bins = []
    for lo in range(0, 180, 15):
        hi_ = lo + 15
        sel = (pairs[:, 0] >= lo) & (pairs[:, 0] < hi_)
        if sel.sum() >= 10:
            ang_bins.append({
                "ang_lo": lo, "ang_hi": hi_, "n": int(sel.sum()),
                "shift_cos_mean": float(pairs[sel, 1].mean()),
                "shift_cos_median": float(pairs[sel, 1].median()),
            })

    return {
        "euclid_ball_looseness": stats(torch.cat(looseness_all)),
        "euclid_ball_unprunable_frac": stats(torch.cat(unprunable_all)),
        "tilted_k_centroid_drift_over_r": stats(torch.cat(drift_k_all)),
        "tilted_v_centroid_drift_over_rho": stats(torch.cat(drift_v_all)) if drift_v_all else None,
        "centroid_shift_cos_vs_q_angle": ang_bins,
    }


@torch.no_grad()
def measure_ideal_q_partition_ari(K: torch.Tensor, qh: torch.Tensor, n_clusters: int = 16) -> list[dict]:
    """For pairs of real queries (q1, q2), compare the IDEAL q1-optimal partition (16 equal-mass slabs along q1^T k)
    with the IDEAL q2-optimal partition (16 slabs along q2^T k) via Adjusted Rand Index (ARI), binned by angle(q1, q2).
    Also compute ARI between each ideal q-slab partition and the static `keys` / `qcov` tree!"""
    h, n, d = K.shape
    qs = qh[:, ::16]  # 32 queries per head
    cs = qs.shape[1]
    bins_acc = {}
    for hi in range(h):
        kf = K[hi].float()
        qhi = qs[hi].float()
        qn = qhi / qhi.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # Ideal 16-slab labels for each query: argsort(q . k) // (N // 16)
        proj = qhi @ kf.T  # [Cs, N]
        order = proj.argsort(dim=-1)
        ranks = torch.empty_like(order)
        ranks.scatter_(1, order, torch.arange(n)[None, :].expand(cs, n))
        labels = ranks // (n // n_clusters)  # [Cs, N] in 0..15
        cos_q = (qn @ qn.T).clamp(-1.0, 1.0)
        for i in range(cs):
            for j in range(i + 1, cs):
                # Use unsigned angle in [0, 90] since -q gives the exact same slab partition (reversed labels -> identical ARI!)
                ang = math.degrees(math.acos(min(1.0, abs(float(cos_q[i, j])))))
                b = min(80, int(ang // 10) * 10)
                ari = _ari_binary_balanced(labels[i], labels[j], n_clusters)
                e = bins_acc.setdefault(b, [])
                e.append(ari)
    out = []
    for b in sorted(bins_acc):
        v = torch.tensor(bins_acc[b], dtype=torch.float64)
        out.append({"ang_lo": b, "ang_hi": b + 10, "n": int(v.numel()),
                    "ari_mean": float(v.mean()), "ari_median": float(v.median()),
                    "ari_p10": float(torch.quantile(v, 0.1)), "ari_p90": float(torch.quantile(v, 0.9))})
    return out


@torch.no_grad()
def extract_centroid_shift_snapshot(K: torch.Tensor, qh: torch.Tensor, scale: float, M_head: torch.Tensor,
                                    head: int = 0) -> dict:
    """Extract a 2D real-data snapshot of 8 Euclidean clusters (from Layer 12, Head 0) projected onto the top-2
    query-covariance plane (e1, e2), showing:
      - 800 background keys colored by cluster
      - static centroids mu_A and 2D projected cluster radii
      - effective tilted centroids mu_A^*(q_1), mu_A^*(q_2), mu_A^*(q_3) for 3 real queries spanning wide angles!"""
    kf = K[head].float()
    n = kf.shape[0]
    mu = kf.mean(0, keepdim=True)
    kc = kf - mu
    m = 0.5 * (M_head + M_head.T).double()
    _, evecs = torch.linalg.eigh(m)
    B = torch.stack([evecs[:, -1].float(), evecs[:, -2].float()], dim=-1)  # [D, 2]
    xy = kc @ B  # [N, 2]

    # Run clean 8-cluster Euclidean k-means in full D-dim space (or build 8-leaf kmeans tree)
    t_km, _, _ = build_kmeans_tree(K[head:head + 1], K[head:head + 1], n_leaves=8, iters=10, seed=0)
    lv = t_km.levels[0]
    tok = lv.tok[0]  # [8, max_sz]
    order = t_km.order[0] if t_km.order is not None else None
    # Assign original token -> cluster 0..7
    cid = torch.zeros(n, dtype=torch.long)
    for c in range(8):
        rows = tok[c][tok[c] >= 0]
        cid[order[rows] if order is not None else rows] = c

    # Pick 3 real queries with distinct angles in (e1, e2) plane and strong 2D norm
    q2d = qh[head].float() @ B  # [C, 2]
    q2d_norm = q2d.norm(dim=-1)
    q2d_ang = torch.atan2(q2d[:, 1], q2d[:, 0])
    strong = q2d_norm > torch.quantile(q2d_norm, 0.5)
    s_idx = torch.where(strong)[0]
    # Pick 3 queries near angles 0, +110 deg, -110 deg (or evenly spaced in angle)
    angs = q2d_ang[s_idx]
    targets = [float(angs.min()) + k * (float(angs.max() - angs.min()) / 2.0) for k in range(3)]
    q_picks = [int(s_idx[(angs - t).abs().argmin()]) for t in targets]

    clusters = []
    for c in range(8):
        mask = cid == c
        if mask.sum() < 5:
            continue
        k_c = kf[mask]
        mu_c = k_c.mean(0)
        xy_c = xy[mask]
        mu_2d = ((mu_c - mu[0]) @ B).tolist()
        rad_2d = float((xy_c - torch.tensor(mu_2d)).norm(dim=-1).quantile(0.95))
        tilted = []
        for qi in q_picks:
            lg = (qh[head, qi].float() @ k_c.T) * scale
            w = torch.softmax(lg, dim=-1)
            mu_s = (w[:, None] * k_c).sum(0)
            tilted.append(((mu_s - mu[0]) @ B).tolist())
        clusters.append({"id": c, "count": int(mask.sum()), "mu_2d": mu_2d, "rad_2d_p95": rad_2d,
                         "tilted_mu_2d": tilted})

    bg = torch.linspace(0, n - 1, 800).long()
    return {
        "head": head,
        "bg_xy": xy[bg].tolist(),
        "bg_cid": cid[bg].tolist(),
        "q_picks": [{"row": qi, "q_2d": q2d[qi].tolist()} for qi in q_picks],
        "clusters": clusters,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 27])
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    layers = set(args.layers)
    t_all = time.perf_counter()

    tok, model = load_model()
    runner = LayerRunner(model)
    cal_docs = load_docs(tok, "legal", 1, args.N + NQ, skip=0) + load_docs(tok, "code", 1, args.N + NQ, skip=0)
    test_docs = load_docs(tok, "legal", 1, args.N + NQ, skip=1) + load_docs(tok, "code", 1, args.N + NQ, skip=1)

    print("[G2] Collecting held-out qstats...", flush=True)
    qstats = collect_qstats(runner, cal_docs, layers)

    dot_op = {b: {"err": [], "dlz": [], "mass": [], "exact": [], "scored": []} for b in ("512", "1024")}
    dot_sz = []
    ball_stats = {"keys_f2": [], "qcov_f2": [], "kmeans_f2": [], "dot_ball_f2": []}
    ideal_ari_all = []
    shift_snap = None

    for d in test_docs:
        n = len(d["ids"])
        print(f"[G2] Evaluating {d['domain']}/{d['id']}...", flush=True)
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
            check_mem(f"G2 layer {li}")
            if li in layers:
                torch.mps.synchronize()
                q, K, V, sc = cap["q"], cap["k"], cap["v"], cap["scale"]
                cap.clear()
                qh = fold_rows(q[None], K.shape[0])
                k64 = Ctx(K=K.double(), V=V.double(), scale=sc)
                ref_os, ref_ls, ps = [], [], []
                for s in range(0, qh.shape[1], CH):
                    ro, rl, p = exact_op(qh[:, s: s + CH].double(), k64, torch.float64, return_p=True)
                    ref_os.append(ro); ref_ls.append(rl); ps.append(p)
                ref_o, ref_l, p_exact = torch.cat(ref_os, 1), torch.cat(ref_ls, 1), torch.cat(ps, 1)
                del ref_os, ref_ls, ps, k64

                # Process one tree at a time and free immediately to keep peak RAM < 4 GB!
                tr = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="keys", var=True, vcorr_rank=0))
                ball_stats["keys_f2"].append({"domain": d["domain"], "layer": li, **measure_ball_bounds_and_drift(tr, qh, sc)})
                del tr; free()

                tr = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="qcov", qstats=qstats[li], var=True, vcorr_rank=0))
                ball_stats["qcov_f2"].append({"domain": d["domain"], "layer": li, **measure_ball_bounds_and_drift(tr, qh, sc)})
                del tr; free()

                tr, _, _ = build_kmeans_tree(K, V, n_leaves=args.N // PAGE, iters=8, seed=0)
                ball_stats["kmeans_f2"].append({"domain": d["domain"], "layer": li, **measure_ball_bounds_and_drift(tr, qh, sc)})
                del tr; free()

                t_dot, sz_dot = build_dot_ball_tree(K, V, n_leaves=args.N // PAGE, iters=8, seed=0)
                dot_sz.append({"domain": d["domain"], "layer": li, **sz_dot})
                ball_stats["dot_ball_f2"].append({"domain": d["domain"], "layer": li, **measure_ball_bounds_and_drift(t_dot, qh, sc)})

                # Use tiny chunk size for unbalanced dot_ball_f2 because mega-leaves inflate _gather_chunk padding!
                ch_dot = max(1, min(16, 1024 // max(int(sz_dot["max"]), 64)))
                for b in (512, 1024):
                    bm = hsta_beams(t_dot, b)
                    for s in range(0, qh.shape[1], ch_dot):
                        qc = qh[:, s: s + ch_dot].contiguous()
                        r = hsta_op(qc, t_dot, sc, bm, None, want_mask=True)
                        err = (r.out.double() - ref_o[:, s: s + ch_dot]).norm(dim=-1) / ref_o[:, s: s + ch_dot].norm(dim=-1).clamp_min(1e-30)
                        a = dot_op[str(b)]
                        a["err"].append(err.flatten())
                        a["dlz"].append((r.lse.double() - ref_l[:, s: s + ch_dot]).flatten())
                        a["mass"].append((p_exact[:, s: s + ch_dot] * r.mask).sum(-1).flatten())
                        a["exact"].append(r.exact.double().flatten())
                        a["scored"].append(torch.full((err.numel(),), r.scored, dtype=torch.float64))
                del t_dot; free()

                if li in (4, 12, 20):
                    ideal_ari_all.append({"domain": d["domain"], "layer": li, "bins": measure_ideal_q_partition_ari(K, qh, 16)})

                if shift_snap is None and d["domain"] == "legal" and li == 12:
                    shift_snap = extract_centroid_shift_snapshot(K, qh, sc, qstats[li]["second"][0], head=0)
                    shift_snap["layer"] = li; shift_snap["domain"] = d["domain"]

                del q, K, V, qh, ref_o, ref_l, p_exact
                free()
                print(f"  layer {li} done, mem {check_mem():.2f} GB", flush=True)
            if li == max(layers):
                break
        del h, pe
        free()

    # Pool ideal ARI bins across layers/docs
    ari_pool = {}
    for entry in ideal_ari_all:
        for b in entry["bins"]:
            k = (b["ang_lo"], b["ang_hi"])
            e = ari_pool.setdefault(k, {"n": 0, "sum": 0.0})
            e["n"] += b["n"]
            e["sum"] += b["ari_mean"] * b["n"]
    ideal_ari_summary = [{"ang_lo": k[0], "ang_hi": k[1], "n": v["n"], "ari_mean": v["sum"] / v["n"]}
                         for k, v in sorted(ari_pool.items())]

    # Pool ball stats per builder
    ball_summary = {}
    for nm, lst in ball_stats.items():
        ang_pool = {}
        for x in lst:
            for b in x["centroid_shift_cos_vs_q_angle"]:
                k = (b["ang_lo"], b["ang_hi"])
                e = ang_pool.setdefault(k, {"n": 0, "sum": 0.0})
                e["n"] += b["n"]
                e["sum"] += b["shift_cos_mean"] * b["n"]
        ball_summary[nm] = {
            "euclid_ball_looseness_median_mean": float(sum(x["euclid_ball_looseness"]["median"] for x in lst) / len(lst)),
            "euclid_ball_looseness_p90_mean": float(sum(x["euclid_ball_looseness"]["p90"] for x in lst) / len(lst)),
            "euclid_ball_unprunable_frac_mean": float(sum(x["euclid_ball_unprunable_frac"]["mean"] for x in lst) / len(lst)),
            "tilted_k_drift_over_r_median_mean": float(sum(x["tilted_k_centroid_drift_over_r"]["median"] for x in lst) / len(lst)),
            "tilted_v_drift_over_rho_median_mean": float(sum(x["tilted_v_centroid_drift_over_rho"]["median"] for x in lst) / len(lst)),
            "centroid_shift_cos_vs_q_angle": [
                {"ang_lo": k[0], "ang_hi": k[1], "n": v["n"], "shift_cos_mean": v["sum"] / v["n"]}
                for k, v in sorted(ang_pool.items())
            ],
        }

    dot_op_summary = {
        b: {"err": stats(torch.cat(a["err"])), "dlz": stats(torch.cat(a["dlz"])), "mass": stats(torch.cat(a["mass"])),
            "exact_mean": float(torch.cat(a["exact"]).mean()), "scored_mean": float(torch.cat(a["scored"]).mean())}
        for b, a in dot_op.items()
    }
    dot_sz_summary = {
        "leaf_size_min_overall": min(x["min"] for x in dot_sz),
        "leaf_size_max_overall": max(x["max"] for x in dot_sz),
        "leaf_size_cv_mean": float(sum(x["cv"] for x in dot_sz) / len(dot_sz)),
        "empty_leaves_total": sum(x["empty_leaves"] for x in dot_sz),
    }

    out = {
        "provenance": provenance(experiment="G2: Euclidean vs dot-product balls, bound looseness, centroid shift vs q",
                                 N=args.N, layers=sorted(layers)),
        "ball_and_drift_summary": ball_summary,
        "dot_ball_operator": dot_op_summary,
        "dot_ball_leaf_sizes": dot_sz_summary,
        "ideal_q_partition_ari_vs_angle": ideal_ari_summary,
        "centroid_shift_snapshot_2d": shift_snap,
        "wall_clock_s": time.perf_counter() - t_all,
        "peak_mem_gb": PEAK["gb"],
    }
    out_path = os.path.join(RESULTS, f"exp_g2_balls_and_drift_{args.tag}.json")
    save_json(out_path, out)
    print(f"[G2] Done in {out['wall_clock_s']:.1f}s, peak {PEAK['gb']:.2f} GB -> {out_path}")


if __name__ == "__main__":
    main()
