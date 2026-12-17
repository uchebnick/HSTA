"""Experiment E: Real NVMe disk-backed KV cache on real Qwen3-0.6B contexts (N = 16,384).

Writes leaf-ordered bf16 KV pages to a real file on local NVMe storage, opens the file descriptor with macOS
F_NOCACHE (fcntl(fd, 48, 1)) to bypass the OS page cache for honest cold NVMe reads (and also measures OS-cached reads),
and serves leaves through HSTA's TieredLeafStore + split_hsta_attend across 512 real consecutive autoregressive query
positions (C=1 single-token decode and C=16 chunked queries), comparing:
  - real sequential autoregressive query stream (natural temporal locality)
  - uniformly shuffled / random query baseline (worst-case zero locality)
across resident leaf-cache capacities {6%, 12.5%, 25%, 50%} of leaves at budgets 512 (8 leaves) and 1024 (16 leaves).

Also verifies exact numerical parity (max diff = 0) between NVMe TieredLeafStore and in-memory HSTA, and computes
exact architectural projections up to N = 1,048,576 (1M) tokens for Qwen3-0.6B and Qwen3.5-0.8B.

Usage: python paper/experiments/exp_e_disk_kv.py --N 16384 --tag main
"""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gtree  # noqa: E402
import hsta  # noqa: E402
from gtree.leaf_store import TieredLeafStore  # noqa: E402
from common import (  # noqa: E402
    LayerRunner, PAGE, PEAK, RESULTS,
    causal_dense, check_mem, fold_rows, free, hsta_beams,
    load_docs, load_model, provenance, save_json,
)

F_NOCACHE = 48  # macOS fcntl flag: bypass unified buffer cache (direct NVMe I/O)
NQ = 512


class DiskKVBacking:
    """Contiguous leaf-page binary store on local NVMe: layout [H, n_leaves, 2, leaf_size, D] in bf16 (uint16 view)."""

    def __init__(self, tree_bf16: gtree.GTree, path: str, nocache: bool = True):
        self.path = path
        self.h = tree_bf16.n_kv
        self.n_leaves = tree_bf16.levels[0].count.shape[1]
        self.leaf = tree_bf16.leaf
        self.d = tree_bf16.keys.shape[-1]
        self.dv = tree_bf16.values.shape[-1]
        assert self.d == self.dv
        # Pack leaf-ordered K and V as [H, L, 2, leaf, D] uint16 (bf16 raw bytes)
        k_p = tree_bf16.keys.detach().cpu().to(torch.bfloat16).reshape(self.h, self.n_leaves, self.leaf, self.d)
        v_p = tree_bf16.values.detach().cpu().to(torch.bfloat16).reshape(self.h, self.n_leaves, self.leaf, self.d)
        kv = torch.stack([k_p, v_p], dim=2).contiguous()  # [H, L, 2, leaf, D]
        self.page_bytes = 2 * self.leaf * self.d * 2  # bytes per (head, leaf) page
        with open(path, "wb") as f:
            f.write(kv.view(torch.uint16).numpy().tobytes())
            f.flush()
            os.fsync(f.fileno())
        self.fd = os.open(path, os.O_RDONLY)
        self.nocache = False
        if nocache and sys.platform == "darwin":
            try:
                fcntl.fcntl(self.fd, F_NOCACHE, 1)
                self.nocache = True
            except OSError:
                self.nocache = False
        self.io_time_s = 0.0
        self.io_calls = 0
        self.io_bytes = 0

    def fetch_fn(self, head: int, missing_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t0 = time.perf_counter()
        ids = missing_ids.tolist()
        m = len(ids)
        buf = bytearray(m * self.page_bytes)
        mv = memoryview(buf)
        base = head * self.n_leaves
        for i, lid in enumerate(ids):
            off = (base + lid) * self.page_bytes
            data = os.pread(self.fd, self.page_bytes, off)
            mv[i * self.page_bytes: (i + 1) * self.page_bytes] = data
        arr = np.frombuffer(buf, dtype=np.uint16).reshape(m, 2, self.leaf, self.d)
        t = torch.from_numpy(arr.copy()).view(torch.bfloat16)
        self.io_time_s += time.perf_counter() - t0
        self.io_calls += m
        self.io_bytes += m * self.page_bytes
        return t[:, 0].contiguous(), t[:, 1].contiguous()

    def close(self):
        try:
            os.close(self.fd)
        except OSError:
            pass
        try:
            os.unlink(self.path)
        except OSError:
            pass


def _tree_index_bytes(tree: gtree.GTree, dtype_bytes: int = 2) -> dict:
    """Exact byte footprint of the resident tree index (mean_k, mean_v, count, radius, var_k)."""
    nodes = sum(lv.count.shape[1] for lv in tree.levels)
    h, d, dv = tree.n_kv, tree.keys.shape[-1], tree.values.shape[-1]
    base = h * nodes * ((d + dv) * dtype_bytes + 8)  # mean_k + mean_v (bf16) + count/radius (fp32)
    with_var = base + h * nodes * d * dtype_bytes    # + var_k (bf16)
    kv_bytes = h * tree.n_tokens * (d + dv) * dtype_bytes
    return {"nodes_per_head": nodes, "index_base_bytes": base, "index_var_bytes": with_var,
            "full_kv_bytes": kv_bytes, "index_base_pct": 100.0 * base / kv_bytes,
            "index_var_pct": 100.0 * with_var / kv_bytes}


def _analytic_projections() -> list[dict]:
    """Exact byte accounting for Qwen3-0.6B (28 layers, 8 KV heads, D=128) and Qwen3.5-0.8B (6 global layers,
    2 KV heads, D=256) in bf16 with L=64, F=16, budget b0=8 leaves (512 exact tokens) and b0=16 (1024 tokens)."""
    models = [
        {"model": "Qwen3-0.6B", "layers": 28, "h_kv": 8, "d": 128},
        {"model": "Qwen3.5-0.8B (global layers)", "layers": 6, "h_kv": 2, "d": 256},
    ]
    rows = []
    for mc in models:
        bpt = mc["layers"] * mc["h_kv"] * 2 * mc["d"] * 2  # K+V bf16 bytes per token across all stored layers
        for n in (16384, 65536, 131072, 262144, 524288, 1048576):
            full_kv_gb = (n * bpt) / 2**30
            # Tree index (F=16, L=64): M_all ~= (N/64) * (16/15) nodes; mean_k + mean_v (bf16) + count/radius (8B)
            m_all = (n / 64.0) * (16.0 / 15.0)
            idx_bytes = mc["layers"] * mc["h_kv"] * m_all * (2 * mc["d"] * 2 + 8)
            idx_gb = idx_bytes / 2**30
            # Worst-case cold decode step (0% LRU hit) at 512 exact tokens (8 leaves/head) and 1024 tokens (16 leaves)
            read_512_mb = (512 * bpt) / 2**20
            read_1024_mb = (1024 * bpt) / 2**20
            rows.append({
                "model": mc["model"], "N": n, "bytes_per_token": bpt,
                "full_kv_gb": round(full_kv_gb, 3),
                "tree_index_gb": round(idx_gb, 4),
                "index_pct_of_kv": round(100.0 * idx_gb / full_kv_gb, 2),
                "cold_disk_read_mb_b512": round(read_512_mb, 2),
                "cold_disk_read_mb_b1024": round(read_1024_mb, 2),
                "io_reduction_vs_dense_b512": round(n / 512.0, 1),
                "io_reduction_vs_dense_b1024": round(n / 1024.0, 1),
            })
    return rows


@torch.no_grad()
def run_disk_sweep(tree: gtree.GTree, q_seq: torch.Tensor, scale: float, budget: int,
                   cache_fracs: list[float], step_chunk: int, nocache: bool, shuffled: bool = False) -> list[dict]:
    """Stream q_seq [H, NQ_rows, D] through TieredLeafStore backed by real NVMe file."""
    n_leaves = tree.levels[0].count.shape[1]
    beams = hsta_beams(tree, budget)
    b0 = beams[-1]
    full_kv_bytes = tree.n_kv * tree.n_tokens * (tree.keys.shape[-1] + tree.values.shape[-1]) * 2
    idx_info = _tree_index_bytes(tree, dtype_bytes=2)

    # Order queries: real sequential autoregressive stream (position 0, 1, ..., 511; each pos has rep=2 query heads!)
    # q_seq has shape [H, rep * NQ, D] from fold_rows -> reshape to [H, rep, NQ, D] -> transpose to [H, NQ, rep, D]
    h, rt, d = q_seq.shape
    rep = rt // NQ
    q_by_pos = q_seq.reshape(h, rep, NQ, d).transpose(1, 2).contiguous()  # [H, NQ, rep, D]
    if shuffled:
        perm = torch.randperm(NQ, generator=torch.Generator().manual_seed(42))
        q_by_pos = q_by_pos[:, perm]

    # Reference in-memory output on first step to verify bit/numerical parity
    q0 = q_by_pos[:, :step_chunk].reshape(h, step_chunk * rep, d).to(torch.bfloat16)
    ref_out = hsta.split_hsta_attend(q0, tree, beams, scale=scale, chunk=step_chunk * rep)
    if isinstance(ref_out, tuple):
        ref_out = ref_out[0]

    rows = []
    for frac in cache_fracs:
        cap = max(b0 * step_chunk if step_chunk == 1 else min(n_leaves, max(int(round(n_leaves * frac)), b0 * 2)),
                  int(round(n_leaves * frac)))
        cap = min(cap, n_leaves)
        # Ensure cap >= worst-case single step unique leaves
        if cap < b0 * rep * step_chunk:
            # Measure actual max unique leaves per step only if needed; cap at least max(b0*rep, int(n_leaves*frac))
            cap = min(n_leaves, max(cap, b0 * rep))
        fd_tmp, path = tempfile.mkstemp(prefix="hsta_kv_", suffix=".bin")
        os.close(fd_tmp)
        backing = DiskKVBacking(tree, path, nocache=nocache)
        try:
            store = TieredLeafStore(
                n_kv=tree.n_kv, n_leaves=n_leaves, n_tokens=tree.n_tokens, leaf_size=tree.leaf,
                d=d, dv=d, tok=tree.levels[0].tok, fetch_fn=backing.fetch_fn,
                cache_pages_per_head=cap, dtype=torch.bfloat16, device="cpu",
            )
            max_diff = 0.0
            n_steps = NQ // step_chunk
            t_start = time.perf_counter()
            step_misses = []
            for st in range(n_steps):
                qs = q_by_pos[:, st * step_chunk: (st + 1) * step_chunk].reshape(h, step_chunk * rep, d).to(torch.bfloat16)
                info = {}
                try:
                    out = hsta.split_hsta_attend(qs, tree, beams, scale=scale, chunk=step_chunk * rep,
                                                 info=info, leaf_store=store, collect_io_stats=True)
                except RuntimeError as e:
                    # Skip if chunk unique leaves exceed tiny cache cap
                    rows.append({"cache_frac": frac, "cache_pages_per_head": cap, "skipped": str(e)})
                    break
                if st == 0:
                    o_t = out[0] if isinstance(out, tuple) else out
                    max_diff = float((o_t.float() - ref_out.float()).abs().max())
                step_misses.append(info["io_stats"].cache_misses)
            else:
                total_s = time.perf_counter() - t_start
                cs = store.cumulative_stats
                # Steady-state stats (second half of stream, after initial cold-cache warmup)
                steady_misses = step_misses[n_steps // 2:]
                steady_disk_bytes_per_step = (sum(steady_misses) / len(steady_misses)) * backing.page_bytes
                # All-stream stats
                disk_bytes_per_step = backing.io_bytes / n_steps
                cache_bytes = h * cap * backing.page_bytes
                resident_bytes = idx_info["index_base_bytes"] + cache_bytes
                rows.append({
                    "cache_frac": frac,
                    "cache_pages_per_head": cap,
                    "n_steps": n_steps,
                    "step_positions": step_chunk,
                    "nocache_enabled": backing.nocache,
                    "hit_rate_overall": round(cs.hit_rate, 4),
                    "reuse_factor": round(cs.reuse_factor, 3),
                    "total_unique_refs_per_step": round(cs.unique_leaves / n_steps, 2),
                    "disk_mb_per_step_overall": round(disk_bytes_per_step / 2**20, 4),
                    "disk_mb_per_step_steady": round(steady_disk_bytes_per_step / 2**20, 4),
                    "dense_kv_mb_per_step": round(full_kv_bytes / 2**20, 3),
                    "io_reduction_overall": round(full_kv_bytes / max(disk_bytes_per_step, 1.0), 1),
                    "io_reduction_steady": round(full_kv_bytes / max(steady_disk_bytes_per_step, 1.0), 1),
                    "nvme_io_ms_per_step": round(1000.0 * backing.io_time_s / n_steps, 3),
                    "nvme_io_us_per_page": round(1e6 * backing.io_time_s / max(backing.io_calls, 1), 1),
                    "nvme_throughput_mb_s": round((backing.io_bytes / 2**20) / max(backing.io_time_s, 1e-9), 1),
                    "resident_index_mb": round(idx_info["index_base_bytes"] / 2**20, 3),
                    "resident_cache_mb": round(cache_bytes / 2**20, 3),
                    "resident_total_mb": round(resident_bytes / 2**20, 3),
                    "resident_pct_of_kv": round(100.0 * resident_bytes / full_kv_bytes, 2),
                    "max_diff_vs_inmem": max_diff,
                })
        finally:
            backing.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, default=16384)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 24])
    ap.add_argument("--tag", default="main")
    args = ap.parse_args()
    layers = set(args.layers)
    t_all = time.perf_counter()

    tok, model = load_model()
    runner = LayerRunner(model)
    cal_docs = load_docs(tok, "legal", 1, 8192 + 256, skip=0) + load_docs(tok, "code", 1, 8192 + 256, skip=0)
    from exp_g_geometry import collect_qstats
    print("[E] Collecting held-out qstats...", flush=True)
    qstats = collect_qstats(runner, cal_docs, layers)

    # Unseen 16K + 512 doc (legal)
    doc = load_docs(tok, "legal", 1, args.N + NQ, skip=1)[0]
    n = len(doc["ids"])
    print(f"[E] Prefilling {doc['domain']}/{doc['id']} (N={args.N} + {NQ} autoregressive queries)...", flush=True)
    cap = {}

    def fn(li, q, k, v, scale):
        o = causal_dense(q, k, v, scale)
        if li in layers:
            cap["q"] = q[0, :, n - NQ:].float().cpu()
            cap["k"] = k[0, :, : n - NQ].to(torch.bfloat16).cpu()
            cap["v"] = v[0, :, : n - NQ].to(torch.bfloat16).cpu()
            cap["scale"] = scale
        return o

    results_by_layer = {}
    h = runner.embed(doc["ids"])
    pe = runner.rope(h, 0)
    for li in range(runner.n_layers):
        h = runner.layer(li, h, pe, fn)
        check_mem(f"E layer {li}")
        if li in layers:
            torch.mps.synchronize()
            q, K, V, sc = cap["q"], cap["k"], cap["v"], cap["scale"]
            cap.clear()
            qh = fold_rows(q[None], K.shape[0])
            # Build qcov F=16 tree (compact index, hardware-aligned fanout)
            tree = gtree.to_leaf_layout(
                gtree.build_tree(K, V, leaf=PAGE, fanout=16, split="qcov", qstats=qstats[li], var=True)
            )
            idx_info = _tree_index_bytes(tree, dtype_bytes=2)
            print(f"  layer {li}: full KV={idx_info['full_kv_bytes']/2**20:.1f} MB, "
                  f"index={idx_info['index_base_bytes']/2**20:.2f} MB ({idx_info['index_base_pct']:.2f}%)", flush=True)
            lr = {"index_info": idx_info}
            # 1. Real sequential decode C=1, F_NOCACHE (cold NVMe), budgets 512 and 1024
            lr["decode_C1_b512_nocache"] = run_disk_sweep(tree, qh, sc, 512, [0.0625, 0.125, 0.25, 0.50], 1, nocache=True, shuffled=False)
            lr["decode_C1_b1024_nocache"] = run_disk_sweep(tree, qh, sc, 1024, [0.125, 0.25, 0.50], 1, nocache=True, shuffled=False)
            # 2. Shuffled random queries C=1, F_NOCACHE (worst-case zero locality baseline)
            lr["decode_C1_b512_shuffled_nocache"] = run_disk_sweep(tree, qh, sc, 512, [0.0625, 0.125, 0.25, 0.50], 1, nocache=True, shuffled=True)
            # 3. Warm OS page cache comparison at b=512
            lr["decode_C1_b512_cached"] = run_disk_sweep(tree, qh, sc, 512, [0.125, 0.25], 1, nocache=False, shuffled=False)
            # 4. Chunked query stream C=16 (showing intra-chunk deduplication + reuse!)
            lr["chunk_C16_b512_nocache"] = run_disk_sweep(tree, qh, sc, 512, [0.25, 0.50], 16, nocache=True, shuffled=False)
            results_by_layer[str(li)] = lr
            del q, K, V, qh, tree
            free()
            print(f"  layer {li} NVMe sweep done, mem {check_mem():.2f} GB", flush=True)
        if li == max(layers):
            break
    del h, pe
    free()

    # Average across the measured layers for clean headline table
    def avg_sweep(key):
        first = results_by_layer[str(sorted(layers)[0])][key]
        out_list = []
        for idx in range(len(first)):
            if "skipped" in first[idx]:
                continue
            item = {"cache_frac": first[idx]["cache_frac"], "cache_pages_per_head": first[idx]["cache_pages_per_head"]}
            for fk in ("hit_rate_overall", "reuse_factor", "disk_mb_per_step_overall", "disk_mb_per_step_steady",
                       "dense_kv_mb_per_step", "io_reduction_overall", "io_reduction_steady",
                       "nvme_io_ms_per_step", "nvme_io_us_per_page", "nvme_throughput_mb_s",
                       "resident_index_mb", "resident_cache_mb", "resident_total_mb", "resident_pct_of_kv",
                       "max_diff_vs_inmem"):
                vals = [results_by_layer[str(l)][key][idx][fk] for l in sorted(layers)]
                item[fk] = round(sum(vals) / len(vals), 4) if fk != "max_diff_vs_inmem" else max(vals)
            out_list.append(item)
        return out_list

    out = {
        "provenance": provenance(
            experiment="E: Real NVMe disk-backed KV cache via TieredLeafStore + os.pread (macOS F_NOCACHE)",
            N=args.N, n_decode_steps=NQ, layers=sorted(layers), doc=f"{doc['domain']}/{doc['id']}",
            leaf=PAGE, fanout=16, split="qcov (held-out)", dtype="bfloat16",
        ),
        "averaged": {
            "decode_C1_b512_nocache": avg_sweep("decode_C1_b512_nocache"),
            "decode_C1_b1024_nocache": avg_sweep("decode_C1_b1024_nocache"),
            "decode_C1_b512_shuffled_nocache": avg_sweep("decode_C1_b512_shuffled_nocache"),
            "decode_C1_b512_cached": avg_sweep("decode_C1_b512_cached"),
            "chunk_C16_b512_nocache": avg_sweep("chunk_C16_b512_nocache"),
        },
        "per_layer": results_by_layer,
        "analytic_1M_projections": _analytic_projections(),
        "wall_clock_s": time.perf_counter() - t_all,
        "peak_mem_gb": PEAK["gb"],
    }
    out_path = os.path.join(RESULTS, f"exp_e_disk_kv_{args.tag}.json")
    save_json(out_path, out)
    print(f"[E] Done in {out['wall_clock_s']:.1f}s, peak {PEAK['gb']:.2f} GB -> {out_path}")


if __name__ == "__main__":
    main()
