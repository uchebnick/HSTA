"""Experiment A: Operator-level accuracy vs. exact-token budget on real Qwen3-0.6B KV caches (N = 8192, 16384).

Compares 9 methods at matched exact-token budgets {256, 512, 1024, 2048} across 7 layers and 2 domains (legal, code),
with held-out query-covariance statistics (qcov) fit strictly on disjoint calibration documents (skip=0) and evaluated
on unseen test documents (skip=1):
  1. streaming      : 64 sinks + most-recent window (drop rest)
  2. quest          : per-page (64) elementwise min/max bounds, top-k pages (drop rest)
  3. oracle         : top-k pages by true exact attention mass (drop rest; upper bound for drop-based page selectors)
  4. flatmean       : top-k pages exact + all other pages as mean summaries (O(N/L) flat selector)
  5. hsta_keys      : HSTA balanced binary tree (keys split, mean summaries; RecSA-like)
  6. hsta_keys+A    : HSTA keys + Fix A (clamped Jensen mass)
  7. hsta_keys+AB8  : HSTA keys + Fix A + Fix B (rank-8 value-key covariance)
  8. hsta_qcov      : HSTA balanced binary tree (held-out qcov metric T = E[qq^T]^{1/2})
  9. hsta_qcov+B8   : HSTA held-out qcov + Fix B (rank-8 value-key covariance)

Usage: python paper/experiments/exp_a_operator.py --N 8192 16384 --docs 2 --tag main
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtree  # noqa: E402
from gtree.attend import GTreeOpts  # noqa: E402
from common import (  # noqa: E402
    Ctx, LayerRunner, MemoryGuard, PAGE, PEAK, RESULTS, SINKS,
    causal_dense, check_mem, exact_op, fold_rows, free, hsta_beams, hsta_op,
    load_docs, load_model, make_ctx, page_op, provenance, save_json, stats, streaming_op,
)
from exp_g_geometry import collect_qstats  # noqa: E402

METHODS = [
    "streaming", "quest", "oracle", "flatmean",
    "hsta_keys", "hsta_keys+A", "hsta_keys+AB8",
    "hsta_qcov_f2", "hsta_qcov_f2+B8", "hsta_qcov_f16", "hsta_qcov_f16+B8",
]
NQ = 256
CH = 64

OPTS_A = GTreeOpts(jensen_logits=True, jensen_select=False)
OPTS_AB8 = GTreeOpts(jensen_logits=True, jensen_select=False, vcorr_rank=8)
OPTS_B8 = GTreeOpts(jensen_logits=False, jensen_select=False, vcorr_rank=8)


def _run_one(name, qc, ctx_k, tree_q2, tree_q16, budget, p_exact):
    if name == "streaming":
        return streaming_op(qc, ctx_k, budget, True)
    if name in ("quest", "oracle", "flatmean"):
        return page_op(qc, ctx_k, budget, name, True, p_exact)
    if name == "hsta_keys":
        return hsta_op(qc, ctx_k.tree, ctx_k.scale, hsta_beams(ctx_k.tree, budget), None, True)
    if name == "hsta_keys+A":
        return hsta_op(qc, ctx_k.tree, ctx_k.scale, hsta_beams(ctx_k.tree, budget), OPTS_A, True)
    if name == "hsta_keys+AB8":
        return hsta_op(qc, ctx_k.tree, ctx_k.scale, hsta_beams(ctx_k.tree, budget), OPTS_AB8, True)
    if name == "hsta_qcov_f2":
        return hsta_op(qc, tree_q2, ctx_k.scale, hsta_beams(tree_q2, budget), None, True)
    if name == "hsta_qcov_f2+B8":
        return hsta_op(qc, tree_q2, ctx_k.scale, hsta_beams(tree_q2, budget), OPTS_B8, True)
    if name == "hsta_qcov_f16":
        return hsta_op(qc, tree_q16, ctx_k.scale, hsta_beams(tree_q16, budget), None, True)
    if name == "hsta_qcov_f16+B8":
        return hsta_op(qc, tree_q16, ctx_k.scale, hsta_beams(tree_q16, budget), OPTS_B8, True)
    raise ValueError(name)


@torch.no_grad()
def eval_layer(q, K, V, scale, budgets, fanout, qstat_layer):
    hk = K.shape[0]
    qh = fold_rows(q[None], hk)
    t0 = time.perf_counter()
    ctx_k = make_ctx(K, V, scale, fanout=2, with_tree=True, vcorr_rank=8)
    tree_q2 = gtree.to_leaf_layout(
        gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="qcov", qstats=qstat_layer, var=False, vcorr_rank=8)
    )
    tree_q16 = gtree.to_leaf_layout(
        gtree.build_tree(K, V, leaf=PAGE, fanout=16, split="qcov", qstats=qstat_layer, var=False, vcorr_rank=8)
    )
    t_build = time.perf_counter() - t0
    acc = {m: {b: {"err": [], "dlz": [], "mass": [], "exact": [], "scored": []} for b in budgets} for m in METHODS}
    k64 = Ctx(K=K.double(), V=V.double(), scale=scale)
    for s in range(0, qh.shape[1], CH):
        qc = qh[:, s: s + CH].contiguous()
        ref_o, ref_l, p = exact_op(qc.double(), k64, torch.float64, return_p=True)
        for m in METHODS:
            for b in budgets:
                r = _run_one(m, qc, ctx_k, tree_q2, tree_q16, b, p)
                err = (r.out.double() - ref_o).norm(dim=-1) / ref_o.norm(dim=-1).clamp_min(1e-30)
                a = acc[m][b]
                a["err"].append(err.flatten())
                a["dlz"].append((r.lse.double() - ref_l).flatten())
                a["mass"].append((p * r.mask).sum(-1).flatten())
                a["exact"].append(r.exact.double().flatten())
                a["scored"].append(torch.full((err.numel(),), r.scored, dtype=torch.float64))
        del p, ref_o, ref_l
        check_mem("eval_layer")
    out = {m: {b: {k: torch.cat(v) for k, v in acc[m][b].items()} for b in budgets} for m in METHODS}
    info = {"tree_build_s": t_build, "tree_depth_f2": tree_q2.depth, "tree_depth_f16": tree_q16.depth, "n_pages": K.shape[1] // PAGE}
    del ctx_k, tree_q2, tree_q16, k64
    return out, info


@torch.no_grad()
def run_doc(runner, ids, layers, budgets, fanout, qstats):
    n = len(ids)
    res = {}
    cap = {}

    def fn(li, q, k, v, scale):
        o = causal_dense(q, k, v, scale)
        if li in layers:
            cap["q"] = q[0, :, n - NQ:].float().cpu()
            cap["k"] = k[0, :, : n - NQ].float().cpu()
            cap["v"] = v[0, :, : n - NQ].float().cpu()
            cap["scale"] = scale
        return o

    h = runner.embed(ids)
    pe = runner.rope(h, 0)
    for li in range(runner.n_layers):
        h = runner.layer(li, h, pe, fn)
        if li in layers:
            torch.mps.synchronize()
            t0 = time.perf_counter()
            out, info = eval_layer(cap["q"], cap["k"], cap["v"], cap["scale"], budgets, fanout, qstats[li])
            info["eval_s"] = time.perf_counter() - t0
            res[li] = (out, info)
            cap.clear()
            free()
            print(f"  layer {li:2d}: build {info['tree_build_s']:.1f}s eval {info['eval_s']:.1f}s mem {check_mem(f'layer {li}'):.2f} GB",
                  flush=True)
        else:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            check_mem(f"layer {li}")
        if li == max(layers):
            break
    del h, pe
    free()
    return res


def summarise(rows):
    s = {k: stats(rows[k]) for k in ("err", "dlz", "mass")}
    s["exact_tokens_mean"] = float(rows["exact"].mean())
    s["exact_tokens_max"] = float(rows["exact"].max())
    s["scored_mean"] = float(rows["scored"].mean())
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[8192, 16384])
    ap.add_argument("--docs", type=int, default=2, help="held-out test documents per domain")
    ap.add_argument("--domains", nargs="+", default=["legal", "code"])
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 16, 20, 27])
    ap.add_argument("--budgets", type=int, nargs="+", default=[256, 512, 1024, 2048])
    ap.add_argument("--fanout", type=int, default=2)
    ap.add_argument("--cal-N", type=int, default=0, help="calibration prefix length (0 = max(N))")
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    layers = set(args.layers)
    t_all = time.perf_counter()
    tok, model = load_model()
    runner = LayerRunner(model)

    # Disjoint calibration docs (skip=0) for held-out qcov
    cal_n = args.cal_N if args.cal_N > 0 else max(args.N)
    cal_docs = load_docs(tok, "legal", 1, cal_n + NQ, skip=0) + load_docs(tok, "code", 1, cal_n + NQ, skip=0)
    print(f"[A] Collecting held-out calibration qstats (skip=0, cal_N={cal_n})...", flush=True)
    qstats = collect_qstats(runner, cal_docs, layers)
    print(f"[A] Calibration done, mem {check_mem():.2f} GB", flush=True)

    out_path = os.path.join(RESULTS, f"exp_a_operator_{args.tag}.json")
    result = {"provenance": provenance(
        experiment="A: operator-level accuracy vs exact-token budget on real Qwen3-0.6B KV (held-out qcov)",
        datasets={"legal": "HFforLegal/case-law (US opinions, shard us-00000)",
                  "code": "concatenated Python sources of torch / transformers package directories"},
        calibration_docs=[f"{d['domain']}/{d['id']}" for d in cal_docs],
        N=args.N, docs_per_domain=args.docs, layers=sorted(layers), budgets=args.budgets, n_query_positions=NQ,
        leaf=PAGE, fanout=args.fanout, sinks=SINKS, page=PAGE),
        "methods": METHODS, "per_N": {}, "per_doc": {}}

    for n in args.N:
        pooled = {m: {b: None for b in args.budgets} for m in METHODS}
        per_layer = {m: {b: {} for b in args.budgets} for m in METHODS}
        for dom in args.domains:
            docs = load_docs(tok, dom, args.docs, n + NQ, skip=1)
            for d in docs:
                key = f"N{n}/{dom}/{d['id']}"
                print(f"[A] {key}", flush=True)
                t0 = time.perf_counter()
                try:
                    res = run_doc(runner, d["ids"], layers, args.budgets, args.fanout, qstats)
                except MemoryGuard as e:
                    print("MEMORY GUARD:", e, flush=True)
                    result["aborted"] = str(e)
                    save_json(out_path, result)
                    return
                doc_sum = {"time_s": time.perf_counter() - t0, "layers": {}}
                for li, (out, info) in res.items():
                    doc_sum["layers"][str(li)] = {"info": info}
                    for m in METHODS:
                        for b in args.budgets:
                            r = out[m][b]
                            per_layer[m][b].setdefault(li, []).append(r)
                            pooled[m][b] = r if pooled[m][b] is None else {k: torch.cat([pooled[m][b][k], r[k]]) for k in r}
                            doc_sum["layers"][str(li)][f"{m}@{b}"] = {
                                "err_median": float(r["err"].median()),
                                "dlz_median": float(r["dlz"].median()),
                                "mass_median": float(r["mass"].median()),
                            }
                result["per_doc"][key] = doc_sum
                print(f"  doc done in {doc_sum['time_s']:.0f}s, peak {PEAK['gb']:.2f} GB", flush=True)
        tab = {}
        for m in METHODS:
            tab[m] = {}
            for b in args.budgets:
                s = summarise(pooled[m][b])
                s["per_layer_err_median"] = {str(li): float(torch.cat([x["err"] for x in v]).median())
                                             for li, v in sorted(per_layer[m][b].items())}
                s["per_layer_dlz_median"] = {str(li): float(torch.cat([x["dlz"] for x in v]).median())
                                             for li, v in sorted(per_layer[m][b].items())}
                tab[m][str(b)] = s
        result["per_N"][str(n)] = tab
        save_json(out_path, result)
    result["wall_clock_s"] = time.perf_counter() - t_all
    result["peak_mem_gb"] = PEAK["gb"]
    save_json(out_path, result)
    print(f"[A] Done in {result['wall_clock_s']:.1f}s, peak {PEAK['gb']:.2f} GB -> {out_path}")


if __name__ == "__main__":
    main()
