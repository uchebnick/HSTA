"""Experiment B (End-to-End Training-Free Perplexity) & Experiment C (Beam-to-Exact Convergence) on Qwen3-0.6B.

Exp B: On held-out legal and code documents (prefix N = 8192 + eval block 512 tokens; qcov fit strictly on disjoint
calibration documents), replaces prefix attention in ALL 28 layers of Qwen3-0.6B with each method at matched budgets
{512, 1024, 2048}, keeping causal self-attention inside the 512-token eval block exact and merging the two branches via
exact log-sum-exp (LSE). Compares:
  dense, streaming, quest, flatmean, hsta_keys, hsta_keys+A+B8, hsta_qcov, hsta_qcov+B8.
Memory discipline: runs layer-by-layer (only one layer's KV is alive at a time), advancing each method's eval hidden
states sequentially across layers, so peak memory stays < 4.5 GB!

Exp C: On a real N = 8192 context (layers 4, 12, 24), sweeps leaf beam from 1 leaf (64 tokens) up to full beams
(128 leaves = 8192 tokens) for hsta_keys, hsta_keys+A+B8, and hsta_qcov, verifying monotonic convergence to exact
attention (relative error -> 0 at full beams).

Usage: python paper/experiments/exp_b_ppl_and_c_conv.py --N 8192 --eval-len 512 --tag main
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
from common import (  # noqa: E402
    Ctx, LayerRunner, PAGE, PEAK, RESULTS,
    causal_block_lse, causal_dense, check_mem, exact_op, fold_rows, free,
    hsta_beams, hsta_op, load_docs, load_model, make_ctx, merge_lse, page_op,
    provenance, save_json, streaming_op, unfold_rows,
)
from exp_g_geometry import collect_qstats  # noqa: E402

CH = 64


@torch.no_grad()
def _eval_prefix_method(method: str, q_eval_h: torch.Tensor, ctx_keys: Ctx, tree_qcov2: gtree.GTree,
                        tree_qcov16: gtree.GTree, budget: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one sparse method on eval queries q_eval_h [H, R, D] over the prefix cache in chunks of CH=64.
    Returns (out [H, R, D], lse [H, R]) in float32."""
    outs, lses = [], []
    for s in range(0, q_eval_h.shape[1], CH):
        qc = q_eval_h[:, s: s + CH].contiguous()
        if method == "streaming":
            r = streaming_op(qc, ctx_keys, budget)
        elif method == "quest":
            r = page_op(qc, ctx_keys, budget, "quest")
        elif method == "flatmean":
            r = page_op(qc, ctx_keys, budget, "flatmean")
        elif method == "hsta_keys":
            r = hsta_op(qc, ctx_keys.tree, ctx_keys.scale, hsta_beams(ctx_keys.tree, budget), None)
        elif method == "hsta_keys+AB8":
            opts = GTreeOpts(jensen_logits=True, jensen_select=False, vcorr_rank=8)
            r = hsta_op(qc, ctx_keys.tree, ctx_keys.scale, hsta_beams(ctx_keys.tree, budget), opts)
        elif method == "hsta_qcov_f2":
            r = hsta_op(qc, tree_qcov2, ctx_keys.scale, hsta_beams(tree_qcov2, budget), None)
        elif method == "hsta_qcov_f16":
            r = hsta_op(qc, tree_qcov16, ctx_keys.scale, hsta_beams(tree_qcov16, budget), None)
        elif method == "hsta_qcov_f16+B8":
            opts = GTreeOpts(jensen_logits=False, jensen_select=False, vcorr_rank=8)
            r = hsta_op(qc, tree_qcov16, ctx_keys.scale, hsta_beams(tree_qcov16, budget), opts)
        else:
            raise ValueError(method)
        outs.append(r.out)
        lses.append(r.lse)
    return torch.cat(outs, dim=1), torch.cat(lses, dim=1)


@torch.no_grad()
def run_exp_b_doc(runner: LayerRunner, ids: list[int], prefix_len: int, eval_len: int,
                  qstats_all: dict, configs: list[tuple[str, int]]) -> dict:
    """Layer-by-layer exact prefix prefill + per-config sparse eval pass across ALL 28 layers."""
    # Prefix tokens: ids[:prefix_len], eval tokens: ids[prefix_len : prefix_len + eval_len]
    # Note: to predict targets ids[prefix_len : prefix_len + eval_len], positions [prefix_len-1 .. prefix_len+eval_len-2]
    # feed into lm_head. Even cleaner: feed eval_ids = ids[prefix_len : prefix_len + eval_len], evaluate NLL of
    # positions 0..eval_len-2 predicting ids[prefix_len+1 .. prefix_len+eval_len-1] (eval_len - 1 targets)!
    pref_ids = ids[:prefix_len]
    eval_ids = ids[prefix_len: prefix_len + eval_len]
    targets = eval_ids[1:]

    h_pref = runner.embed(pref_ids)
    pe_pref = runner.rope(h_pref, 0)
    h_eval_init = runner.embed(eval_ids)
    pe_eval = runner.rope(h_eval_init, prefix_len)

    # Keep one [1, eval_len, d_model] tensor per config (tiny: 512 * 1024 * 2 B = 1 MB each!)
    h_states = {"dense": h_eval_init.clone()}
    for nm, b in configs:
        h_states[f"{nm}@{b}"] = h_eval_init.clone()

    for li in range(runner.n_layers):
        t0 = time.perf_counter()
        cap = {}

        def fn_pref(l_idx, q, k, v, scale):
            o = causal_dense(q, k, v, scale)
            cap["k"] = k[0].float().cpu()
            cap["v"] = v[0].float().cpu()
            cap["scale"] = scale
            return o

        h_pref = runner.layer(li, h_pref, pe_pref, fn_pref)
        torch.mps.synchronize()
        K_p, V_p, sc = cap["k"], cap["v"], cap["scale"]
        cap.clear()
        hk = K_p.shape[0]

        # Build shared prefix structures once for this layer (keys tree + qcov trees + page stats)
        ctx_keys = make_ctx(K_p, V_p, sc, fanout=2, with_tree=True, vcorr_rank=8)
        tree_qcov2 = gtree.to_leaf_layout(
            gtree.build_tree(K_p, V_p, leaf=PAGE, fanout=2, split="qcov", qstats=qstats_all[li], var=False, vcorr_rank=0)
        )
        tree_qcov16 = gtree.to_leaf_layout(
            gtree.build_tree(K_p, V_p, leaf=PAGE, fanout=16, split="qcov", qstats=qstats_all[li], var=False, vcorr_rank=8)
        )

        # Advance dense eval state
        def fn_dense(l_idx, q, k, v, scale):
            qh = fold_rows(q.float().cpu(), hk)
            ke, ve = k[0].float().cpu(), v[0].float().cpu()
            # Exact prefix + exact causal eval block merged via LSE
            o_p_list, l_p_list = [], []
            c_ctx = Ctx(K=K_p, V=V_p, scale=scale)
            for s in range(0, qh.shape[1], CH):
                op, lp, _ = exact_op(qh[:, s: s + CH], c_ctx, torch.float32)
                o_p_list.append(op); l_p_list.append(lp)
            o_p, l_p = torch.cat(o_p_list, 1), torch.cat(l_p_list, 1)
            o_c, l_c = causal_block_lse(qh, ke, ve, scale)
            o_m, _ = merge_lse(o_p, l_p, o_c, l_c)
            return unfold_rows(o_m, q.shape[1]).to(q.device, q.dtype)

        h_states["dense"] = runner.layer(li, h_states["dense"], pe_eval, fn_dense)

        # Advance each sparse config eval state
        for nm, b in configs:
            key = f"{nm}@{b}"

            def fn_sp(l_idx, q, k, v, scale, _nm=nm, _b=b):
                qh = fold_rows(q.float().cpu(), hk)
                ke, ve = k[0].float().cpu(), v[0].float().cpu()
                o_p, l_p = _eval_prefix_method(_nm, qh, ctx_keys, tree_qcov2, tree_qcov16, _b)
                o_c, l_c = causal_block_lse(qh, ke, ve, scale)
                o_m, _ = merge_lse(o_p, l_p, o_c, l_c)
                return unfold_rows(o_m, q.shape[1]).to(q.device, q.dtype)

            h_states[key] = runner.layer(li, h_states[key], pe_eval, fn_sp)

        del K_p, V_p, ctx_keys, tree_qcov2, tree_qcov16
        free()
        if li % 7 == 0 or li == runner.n_layers - 1:
            print(f"  [B] layer {li:2d}/{runner.n_layers - 1} ({time.perf_counter() - t0:.1f}s), mem {check_mem():.2f} GB", flush=True)

    # Compute NLL & PPL on positions 0..eval_len-2 predicting targets
    res = {}
    for key, hs in h_states.items():
        nll = runner.nll(hs[:, :-1], targets)
        res[key] = {"nll": round(nll, 5), "ppl": round(math.exp(nll), 4)}
    del h_pref, pe_pref, h_eval_init, pe_eval, h_states
    free()
    return res


@torch.no_grad()
def run_exp_c(runner: LayerRunner, doc: dict, n_cache: int, qstats_all: dict, layers=(4, 12, 24)) -> dict:
    """Beam-to-exact convergence on real N=8192 layers: sweep leaf beam [1, 2, 4, 8, 16, 32, 64, 128]."""
    nq = 256
    ids = doc["ids"][: n_cache + nq]
    n = len(ids)
    cap = {}
    layers_s = set(layers)

    def fn(li, q, k, v, scale):
        o = causal_dense(q, k, v, scale)
        if li in layers_s:
            cap["q"] = q[0, :, n - nq:].float().cpu()
            cap["k"] = k[0, :, : n - nq].float().cpu()
            cap["v"] = v[0, :, : n - nq].float().cpu()
            cap["scale"] = scale
        return o

    leaf_beams = [1, 2, 4, 8, 16, 32, 64, 128]
    curves = {nm: {lb: {"err": [], "dlz": []} for lb in leaf_beams}
              for nm in ("hsta_keys", "hsta_keys+AB8", "hsta_qcov", "hsta_qcov+B8")}

    h = runner.embed(ids)
    pe = runner.rope(h, 0)
    for li in range(runner.n_layers):
        h = runner.layer(li, h, pe, fn)
        if li in layers_s:
            torch.mps.synchronize()
            q, K, V, sc = cap["q"], cap["k"], cap["v"], cap["scale"]
            cap.clear()
            qh = fold_rows(q[None], K.shape[0])
            k64 = Ctx(K=K.double(), V=V.double(), scale=sc)
            ref_os, ref_ls = [], []
            for s in range(0, qh.shape[1], CH):
                ro, rl, _ = exact_op(qh[:, s: s + CH].double(), k64, torch.float64)
                ref_os.append(ro); ref_ls.append(rl)
            ref_o, ref_l = torch.cat(ref_os, 1), torch.cat(ref_ls, 1)
            del ref_os, ref_ls, k64

            t_keys = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="keys", var=True, vcorr_rank=8))
            t_qcov = gtree.to_leaf_layout(gtree.build_tree(K, V, leaf=PAGE, fanout=2, split="qcov", qstats=qstats_all[li], var=True, vcorr_rank=8))
            opts_ab = GTreeOpts(jensen_logits=True, jensen_select=False, vcorr_rank=8)
            opts_b = GTreeOpts(jensen_logits=False, jensen_select=False, vcorr_rank=8)

            from gtree.spec import _beams_for_leaf_beam
            for lb in leaf_beams:
                bm = t_keys.full_beams() if lb == 128 else _beams_for_leaf_beam(t_keys, lb)
                for nm, tr, op in [("hsta_keys", t_keys, None), ("hsta_keys+AB8", t_keys, opts_ab),
                                   ("hsta_qcov", t_qcov, None), ("hsta_qcov+B8", t_qcov, opts_b)]:
                    for s in range(0, qh.shape[1], CH):
                        r = hsta_op(qh[:, s: s + CH].contiguous(), tr, sc, bm, op)
                        err = (r.out.double() - ref_o[:, s: s + CH]).norm(dim=-1) / ref_o[:, s: s + CH].norm(dim=-1).clamp_min(1e-30)
                        curves[nm][lb]["err"].append(err.flatten())
                        curves[nm][lb]["dlz"].append((r.lse.double() - ref_l[:, s: s + CH]).flatten())
            del q, K, V, qh, ref_o, ref_l, t_keys, t_qcov
            free()
            print(f"  [C] layer {li} convergence done, mem {check_mem():.2f} GB", flush=True)
        if li == max(layers_s):
            break
    del h, pe
    free()
    out = {}
    for nm, by_lb in curves.items():
        out[nm] = [
            {"leaf_beam": lb, "exact_tokens": lb * PAGE,
             "err_median": float(torch.cat(v["err"]).median()),
             "err_mean": float(torch.cat(v["err"]).mean()),
             "err_max": float(torch.cat(v["err"]).max()),
             "dlz_median": float(torch.cat(v["dlz"]).median())}
            for lb, v in sorted(by_lb.items())
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=8192)
    ap.add_argument("--eval-len", type=int, default=512)
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 1024, 2048])
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    t_all = time.perf_counter()

    tok, model = load_model()
    runner = LayerRunner(model)
    all_layers = set(range(runner.n_layers))

    # Calibrate qcov on 2 disjoint docs (skip=0) across all 28 layers
    cal_docs = load_docs(tok, "legal", 1, args.N + 256, skip=0) + load_docs(tok, "code", 1, args.N + 256, skip=0)
    print("[B+C] Collecting held-out qstats for all 28 layers...", flush=True)
    qstats_all = collect_qstats(runner, cal_docs, all_layers)
    print(f"[B+C] qstats done, mem {check_mem():.2f} GB", flush=True)

    # Test docs (skip=1): 1 legal + 1 code
    test_docs = (load_docs(tok, "legal", 1, args.N + args.eval_len, skip=1)
                 + load_docs(tok, "code", 1, args.N + args.eval_len, skip=1))

    methods = ["streaming", "quest", "flatmean", "hsta_keys", "hsta_keys+AB8", "hsta_qcov_f2", "hsta_qcov_f16", "hsta_qcov_f16+B8"]
    configs = [(m, b) for b in args.budgets for m in methods]

    ppl_per_doc = {}
    for d in test_docs:
        key = f"{d['domain']}/{d['id']}"
        print(f"[B] Running end-to-end PPL on {key} (prefix={args.N}, eval={args.eval_len})...", flush=True)
        ppl_per_doc[key] = run_exp_b_doc(runner, d["ids"], args.N, args.eval_len, qstats_all, configs)
        print("  dense:", ppl_per_doc[key]["dense"], flush=True)

    # Average NLL across domains (exact geometric mean PPL)
    all_keys = ["dense"] + [f"{m}@{b}" for m, b in configs]
    ppl_avg = {}
    dense_nll = sum(ppl_per_doc[dk]["dense"]["nll"] for dk in ppl_per_doc) / len(ppl_per_doc)
    dense_ppl = math.exp(dense_nll)
    for k in all_keys:
        avg_nll = sum(ppl_per_doc[dk][k]["nll"] for dk in ppl_per_doc) / len(ppl_per_doc)
        avg_ppl = math.exp(avg_nll)
        ppl_avg[k] = {
            "nll": round(avg_nll, 5),
            "ppl": round(avg_ppl, 4),
            "delta_nll": round(avg_nll - dense_nll, 5),
            "delta_ppl": round(avg_ppl - dense_ppl, 4),
        }

    print("[C] Running beam-to-exact convergence...", flush=True)
    conv = run_exp_c(runner, test_docs[0], args.N, qstats_all, layers=(4, 12, 24))

    out = {
        "provenance": provenance(
            experiment="B (End-to-end training-free PPL, all 28 layers) & C (Beam-to-exact convergence)",
            prefix_N=args.N, eval_len=args.eval_len, budgets=args.budgets, leaf=PAGE, fanout=2,
            calibration_docs=[f"{d['domain']}/{d['id']}" for d in cal_docs],
            test_docs=[f"{d['domain']}/{d['id']}" for d in test_docs],
        ),
        "exp_b_ppl_avg": ppl_avg,
        "exp_b_ppl_per_doc": ppl_per_doc,
        "exp_c_convergence": conv,
        "wall_clock_s": time.perf_counter() - t_all,
        "peak_mem_gb": PEAK["gb"],
    }
    out_path = os.path.join(RESULTS, f"exp_b_ppl_c_conv_{args.tag}.json")
    save_json(out_path, out)
    print(f"[B+C] Done in {out['wall_clock_s']:.1f}s, peak {PEAK['gb']:.2f} GB -> {out_path}")


if __name__ == "__main__":
    main()
