"""SSD-paged leaf simulation and attention/novelty diagnostics for gtree (gtree.ssd_eval).

Implements Report #2 diagnostics:
  - Attention Mass Recall & Top-K Recall (`compute_attention_mass_recall`, `attention_mass_recall_from_logits`)
  - Cross-Pass Leaf Novelty for looped models (`compute_cross_pass_novelty`)
  - Leaf-page access skew/locality (`gini_coefficient`)
  - Analytical O_DIRECT NVMe stall model (`predict_odirect_stall_us`)
  - Stateful TieredLeafStore LRU stream simulator (`simulate_ssd_leaf_stream`)
  - Lightweight leaf-set LRU simulator (`simulate_ssd_from_leaf_sets`, `simulate_ssd_windows`)
"""

from __future__ import annotations

from collections import OrderedDict
import math
from typing import Iterable

import numpy as np
import torch

from .leaf_store import TieredLeafStore, deduplicate_leaves
from .tree import GTree


def _summary_quantiles(values: np.ndarray) -> dict[str, float]:
    """Computes mean, p5, p10, median, and min over a non-empty 1D numeric array."""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        raise ValueError("cannot compute summary quantiles of an empty array")
    return {
        "mean": float(arr.mean()),
        "p5": float(np.percentile(arr, 5)),
        "p10": float(np.percentile(arr, 10)),
        "median": float(np.median(arr)),
        "min": float(arr.min()),
    }


def summarize_mass_recall_rows(
    mass_recalls: list[float],
    topk_recalls: list[float],
    selected_fracs: list[float],
    *,
    top_k: int = 32,
) -> dict | None:
    """Aggregates per-row mass recall, top-k recall, and selected fraction lists into a summary dict."""
    if not mass_recalls:
        return None
    return {
        "mass_recall": _summary_quantiles(np.asarray(mass_recalls, dtype=np.float64)),
        "topk_recall": _summary_quantiles(np.asarray(topk_recalls, dtype=np.float64)),
        "selected_frac": float(np.mean(np.asarray(selected_fracs, dtype=np.float64))),
        "top_k": int(top_k),
        "n_rows": len(mass_recalls),
    }


def compute_attention_mass_recall(
    exact_weights: torch.Tensor,
    selected_mask: torch.Tensor,
    *,
    top_k: int = 32,
) -> dict:
    """Computes attention probability mass recall and Top-K recall for gtree-selected tokens.

    Args:
      exact_weights: `[..., N]` exact softmax probabilities (non-negative, summing to 1 along last dim).
      selected_mask: `[..., N]` bool mask of tokens selected by gtree.
      top_k: K for Top-K token recall (effective K is `min(top_k, N)`).

    Returns:
      Dict with `mass_recall` and `topk_recall` (`mean`, `p5`, `p10`, `median`, `min`),
      `selected_frac`, `top_k`, and `n_rows`.
    """
    if not isinstance(exact_weights, torch.Tensor) or not isinstance(selected_mask, torch.Tensor):
        raise TypeError("exact_weights and selected_mask must be torch.Tensors")
    if exact_weights.ndim < 1 or exact_weights.shape[-1] < 1:
        raise ValueError("exact_weights must have at least 1 dimension with last dim >= 1")
    if exact_weights.shape != selected_mask.shape:
        raise ValueError(f"shape mismatch: exact_weights {tuple(exact_weights.shape)} vs selected_mask {tuple(selected_mask.shape)}")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    w = exact_weights.detach().to(torch.float64)
    if not torch.isfinite(w).all():
        raise ValueError("exact_weights must be finite")
    if (w < -1e-6).any():
        raise ValueError("exact_weights must be non-negative")
    w = w.clamp_min(0.0)
    row_sums = w.sum(dim=-1)
    if not torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-2, rtol=1e-2):
        raise ValueError("exact_weights must sum to 1 along the last dimension")

    mask = selected_mask.detach().to(torch.bool)
    n = w.shape[-1]
    w_flat = w.reshape(-1, n)
    m_flat = mask.reshape(-1, n)
    if w_flat.shape[0] == 0:
        raise ValueError("exact_weights must have at least one row")

    mass_recall = (w_flat * m_flat.to(torch.float64)).sum(dim=-1)
    k_eff = min(int(top_k), n)
    topk_idx = torch.topk(w_flat, k=k_eff, dim=-1, largest=True, sorted=False).indices
    topk_hits = m_flat.gather(-1, topk_idx).sum(dim=-1).to(torch.float64)
    topk_recall = topk_hits / float(k_eff)
    selected_frac = float(m_flat.to(torch.float64).mean().item())

    return {
        "mass_recall": _summary_quantiles(mass_recall.cpu().numpy()),
        "topk_recall": _summary_quantiles(topk_recall.cpu().numpy()),
        "selected_frac": selected_frac,
        "top_k": int(k_eff),
        "n_rows": int(w_flat.shape[0]),
    }


def attention_mass_recall_from_logits(
    logits: torch.Tensor,
    selected_mask: torch.Tensor,
    top_k: int = 32,
) -> dict:
    """Softmaxes `logits` along the last dimension and delegates to `compute_attention_mass_recall`."""
    if not isinstance(logits, torch.Tensor):
        raise TypeError("logits must be a torch.Tensor")
    if logits.ndim < 1 or logits.shape[-1] < 1:
        raise ValueError("logits must have at least 1 dimension with last dim >= 1")
    weights = torch.softmax(logits.detach().to(torch.float64), dim=-1)
    return compute_attention_mass_recall(weights, selected_mask, top_k=top_k)


def compute_cross_pass_novelty(leaves_by_pass: list[set[int]]) -> dict:
    """Computes cross-pass leaf novelty and step-to-step Jaccard similarity for looped models.

    Args:
      leaves_by_pass: per-pass leaf ID sets `[L_1, L_2, ...]`.

    Returns:
      Dict with `pass_sizes`, `novelty_vs_pass1` (`|L_p \\ L_1| / max(|L_p|, 1)` for `p >= 2`),
      `step_jaccard` (`|L_p & L_{p-1}| / max(|L_p | L_{p-1}|, 1)`), and `total_unique_union`.
    """
    passes = [set(int(x) for x in s) for s in leaves_by_pass]
    pass_sizes = [len(s) for s in passes]
    if not passes:
        return {
            "pass_sizes": [],
            "novelty_vs_pass1": [],
            "step_jaccard": [],
            "total_unique_union": 0,
        }
    p1 = passes[0]
    novelty_vs_pass1 = [len(passes[i] - p1) / max(len(passes[i]), 1) for i in range(1, len(passes))]
    step_jaccard = [
        len(passes[i] & passes[i - 1]) / max(len(passes[i] | passes[i - 1]), 1)
        for i in range(1, len(passes))
    ]
    total_unique_union = len(set().union(*passes))
    return {
        "pass_sizes": pass_sizes,
        "novelty_vs_pass1": novelty_vs_pass1,
        "step_jaccard": step_jaccard,
        "total_unique_union": total_unique_union,
    }


def gini_coefficient(counts: np.ndarray | list[int]) -> float:
    """Exact Gini coefficient in [0, 1] measuring leaf-page access skew/locality."""
    arr = np.asarray(counts, dtype=np.float64).reshape(-1)
    if arr.size == 0:
        return 0.0
    if not np.all(np.isfinite(arr)):
        raise ValueError("counts must be finite")
    if np.any(arr < 0):
        raise ValueError("counts must be non-negative")
    total = float(arr.sum())
    if total == 0.0 or arr.size == 1:
        return 0.0
    arr_sorted = np.sort(arr)
    n = arr_sorted.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    g = float(np.sum((2.0 * idx - n - 1.0) * arr_sorted) / (n * total))
    return float(max(0.0, min(1.0, g)))


def predict_odirect_stall_us(
    *,
    cache_misses: int,
    leaf_page_bytes: int,
    nvme_latency_us: float = 80.0,
    nvme_bw_gbps: float = 6.0,
    max_qd: int = 32,
    compute_overlap_us: float = 50.0,
) -> float:
    """Analytical O_DIRECT NVMe stall time in microseconds (Tutti / LMCache 2026 style)."""
    if cache_misses < 0:
        raise ValueError("cache_misses must be >= 0")
    if leaf_page_bytes < 0:
        raise ValueError("leaf_page_bytes must be >= 0")
    if nvme_latency_us < 0:
        raise ValueError("nvme_latency_us must be >= 0")
    if nvme_bw_gbps <= 0:
        raise ValueError("nvme_bw_gbps must be > 0")
    if max_qd < 1:
        raise ValueError("max_qd must be >= 1")
    if compute_overlap_us < 0:
        raise ValueError("compute_overlap_us must be >= 0")

    if cache_misses == 0:
        return 0.0
    io_us = (math.ceil(cache_misses / max_qd) * nvme_latency_us) + (cache_misses * leaf_page_bytes) / (
        nvme_bw_gbps * 1e3
    )
    return float(max(0.0, io_us - compute_overlap_us))


def _validate_sim_params(cache_frac: float, batch_size: int) -> None:
    if not (0.0 < cache_frac <= 1.0):
        raise ValueError("cache_frac must be in (0, 1]")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")


def _assemble_ssd_summary(
    *,
    total_hits: int,
    total_misses: int,
    total_refs: int,
    total_unique: int,
    total_bytes_ssd_read: int,
    total_bytes_unique: int,
    total_bytes_logical: int,
    total_unique_leaf_tokens: int,
    total_stall_us: float,
    page_counts: np.ndarray,
    attended_tokens: int | None,
    cache_frac: float,
    batch_size: int,
    n_queries: int,
) -> dict:
    """Formats accumulated SSD I/O telemetry into the standard summary dict."""
    total_accesses = total_hits + total_misses
    hit_rate = 1.0 if total_accesses == 0 else float(total_hits / total_accesses)
    denom_q = max(1, n_queries)
    useful = None if attended_tokens is None else float(attended_tokens / max(total_unique_leaf_tokens, 1))
    return {
        "ssd_cache_hit_rate": hit_rate,
        "bytes_ssd_read_per_q": float(total_bytes_ssd_read / denom_q) if n_queries > 0 else 0.0,
        "bytes_unique_per_q": float(total_bytes_unique / denom_q) if n_queries > 0 else 0.0,
        "bytes_logical_per_q": float(total_bytes_logical / denom_q) if n_queries > 0 else 0.0,
        "batch_reuse_factor": float(total_refs / max(1, total_unique)),
        "unique_leaves_per_q": float(total_unique / denom_q) if n_queries > 0 else 0.0,
        "cache_misses_per_q": float(total_misses / denom_q) if n_queries > 0 else 0.0,
        "useful_token_ratio": useful,
        "page_gini": gini_coefficient(page_counts),
        "predicted_stall_us_per_q": float(total_stall_us / denom_q) if n_queries > 0 else 0.0,
        "cache_frac": float(cache_frac),
        "batch_size": int(batch_size),
        "n_queries": int(n_queries),
    }


def simulate_ssd_leaf_stream(
    trees: list[GTree],
    leaf_batches_per_tree: list[list[torch.Tensor]],
    *,
    cache_frac: float = 0.10,
    batch_size: int = 1,
    attended_tokens_per_query: list[int] | None = None,
    nvme_latency_us: float = 80.0,
    nvme_bw_gbps: float = 6.0,
    max_qd: int = 32,
    compute_overlap_us: float = 50.0,
) -> dict:
    """Simulates a sequential query stream over persistent per-tree `TieredLeafStore` LRU caches.

    Args:
      trees: list of `GTree` objects (one per layer or tree).
      leaf_batches_per_tree: `leaf_batches_per_tree[t][q]` is `[H, C_q, B]` leaf-ID tensor for tree `t`, query `q`.
      cache_frac: fraction of each tree's leaves cached in VRAM/RAM (`cap = max(1, round(cache_frac * n_leaves))`).
      batch_size: number of queries coalesced per `TieredLeafStore.resolve` call.
      attended_tokens_per_query: optional per-query count of attended tokens for `useful_token_ratio`.
      nvme_latency_us, nvme_bw_gbps, max_qd, compute_overlap_us: parameters of `predict_odirect_stall_us`.
    """
    _validate_sim_params(cache_frac, batch_size)
    if not trees:
        raise ValueError("trees must be non-empty")
    if len(leaf_batches_per_tree) != len(trees):
        raise ValueError(f"expected {len(trees)} tree batch lists, got {len(leaf_batches_per_tree)}")

    n_queries = len(leaf_batches_per_tree[0])
    if any(len(b) != n_queries for b in leaf_batches_per_tree):
        raise ValueError("all trees must have the same number of queries in leaf_batches_per_tree")
    if attended_tokens_per_query is not None and len(attended_tokens_per_query) != n_queries:
        raise ValueError("attended_tokens_per_query length must match number of queries")

    stores: list[TieredLeafStore] = []
    page_counts: list[np.ndarray] = []
    for tree in trees:
        n_leaves = int(tree.levels[0].count.shape[1])
        cap = max(1, int(round(cache_frac * n_leaves)))
        dev = tree.levels[0].tok.device if tree.levels[0].tok is not None else tree.keys.device
        stores.append(TieredLeafStore.from_tree(tree, cache_pages_per_head=cap, device=dev))
        page_counts.append(np.zeros((tree.n_kv, n_leaves), dtype=np.int64))

    total_unique_leaf_tokens = 0
    total_stall_us = 0.0

    for q0 in range(0, n_queries, batch_size):
        q1 = min(n_queries, q0 + batch_size)
        batch_misses = 0
        batch_bytes_ssd_read = 0
        for t_idx, (tree, store, batches) in enumerate(zip(trees, stores, leaf_batches_per_tree)):
            chunk = [batches[q] for q in range(q0, q1)]
            for item in chunk:
                if item.ndim != 3 or item.shape[0] != tree.n_kv:
                    raise ValueError(f"expected leaf tensor [H={tree.n_kv}, C_q, B], got {tuple(item.shape)}")
            same_b = len({int(t.shape[2]) for t in chunk}) == 1
            if same_b:
                leaf_ids = torch.cat(chunk, dim=1)
            else:
                leaf_ids = torch.cat([t.reshape(tree.n_kv, -1, 1) for t in chunk], dim=1)
            leaf_ids = leaf_ids.to(device=store.device)

            view = store.resolve(leaf_ids, collect_stats=True)
            uniq_list, _csr, _ = deduplicate_leaves(leaf_ids, active=None, build_csr=(batch_size > 1))
            for hi, uniq in enumerate(uniq_list):
                if uniq.numel() > 0:
                    page_counts[t_idx][hi, uniq.detach().cpu().numpy()] += 1

            st = view.io_stats
            batch_misses += st.cache_misses
            batch_bytes_ssd_read += st.bytes_ssd_read
            total_unique_leaf_tokens += st.unique_leaves * int(tree.leaf)

        if batch_misses > 0:
            eff_pb = int(round(batch_bytes_ssd_read / batch_misses))
            total_stall_us += predict_odirect_stall_us(
                cache_misses=batch_misses,
                leaf_page_bytes=eff_pb,
                nvme_latency_us=nvme_latency_us,
                nvme_bw_gbps=nvme_bw_gbps,
                max_qd=max_qd,
                compute_overlap_us=compute_overlap_us,
            )

    total_refs = sum(s.cumulative_stats.total_leaf_refs for s in stores)
    total_unique = sum(s.cumulative_stats.unique_leaves for s in stores)
    total_hits = sum(s.cumulative_stats.cache_hits for s in stores)
    total_misses = sum(s.cumulative_stats.cache_misses for s in stores)
    total_bytes_logical = sum(s.cumulative_stats.bytes_logical for s in stores)
    total_bytes_unique = sum(s.cumulative_stats.bytes_unique for s in stores)
    total_bytes_ssd_read = sum(s.cumulative_stats.bytes_ssd_read for s in stores)
    all_counts = np.concatenate([pc.reshape(-1) for pc in page_counts])
    attended = None if attended_tokens_per_query is None else int(sum(attended_tokens_per_query))

    return _assemble_ssd_summary(
        total_hits=total_hits,
        total_misses=total_misses,
        total_refs=total_refs,
        total_unique=total_unique,
        total_bytes_ssd_read=total_bytes_ssd_read,
        total_bytes_unique=total_bytes_unique,
        total_bytes_logical=total_bytes_logical,
        total_unique_leaf_tokens=total_unique_leaf_tokens,
        total_stall_us=total_stall_us,
        page_counts=all_counts,
        attended_tokens=attended,
        cache_frac=cache_frac,
        batch_size=batch_size,
        n_queries=n_queries,
    )


def _simulate_leaf_sets_raw(
    n_leaves_per_tree: list[int],
    leaf_size: int,
    page_bytes: int,
    per_query_leaf_sets: list[list[Iterable[int]]],
    *,
    cache_frac: float,
    batch_size: int,
    nvme_latency_us: float,
    nvme_bw_gbps: float,
    max_qd: int,
    compute_overlap_us: float,
) -> dict:
    """Runs exact per-tree LRU eviction over a single context's query leaf sets, returning raw counters."""
    if not n_leaves_per_tree or any(n_l < 1 for n_l in n_leaves_per_tree):
        raise ValueError("n_leaves_per_tree must be non-empty with all entries >= 1")
    if leaf_size < 1:
        raise ValueError("leaf_size must be >= 1")
    if page_bytes < 0:
        raise ValueError("page_bytes must be >= 0")

    n_trees = len(n_leaves_per_tree)
    n_queries = len(per_query_leaf_sets)
    for q_idx, q_sets in enumerate(per_query_leaf_sets):
        if len(q_sets) != n_trees:
            raise ValueError(f"query {q_idx} has {len(q_sets)} trees, expected {n_trees}")

    lrus: list[OrderedDict[int, bool]] = [OrderedDict() for _ in range(n_trees)]
    caps = [min(n_l, max(1, int(round(cache_frac * n_l)))) for n_l in n_leaves_per_tree]
    page_counts = [np.zeros(n_l, dtype=np.int64) for n_l in n_leaves_per_tree]

    total_hits = 0
    total_misses = 0
    total_refs = 0
    total_unique = 0
    total_stall_us = 0.0

    for q0 in range(0, n_queries, batch_size):
        q1 = min(n_queries, q0 + batch_size)
        batch_misses = 0
        for t_idx in range(n_trees):
            n_l = n_leaves_per_tree[t_idx]
            cap = caps[t_idx]
            lru = lrus[t_idx]
            q_sets = [set(int(x) for x in per_query_leaf_sets[q][t_idx]) for q in range(q0, q1)]
            total_refs += sum(len(s) for s in q_sets)
            need_list = sorted(set().union(*q_sets))
            if not need_list:
                continue
            if need_list[0] < 0 or need_list[-1] >= n_l:
                raise ValueError(f"leaf id out of range [0, {n_l}) for tree {t_idx}")
            need_set = set(need_list)
            total_unique += len(need_list)
            page_counts[t_idx][need_list] += 1

            if len(need_list) <= cap:
                missing: list[int] = []
                for lid in need_list:
                    if lid in lru:
                        lru.move_to_end(lid)
                        total_hits += 1
                    else:
                        missing.append(lid)
                        total_misses += 1
                        batch_misses += 1
                for lid in missing:
                    if len(lru) >= cap:
                        evicted = None
                        for cand in lru:
                            if cand not in need_set:
                                evicted = cand
                                break
                        if evicted is None:
                            raise RuntimeError("No evictable slot available in LRU cache")
                        del lru[evicted]
                    lru[lid] = True
            else:
                # Analytical streaming fallback when a single chunk exceeds the cache capacity
                for lid in need_list:
                    if lid in lru:
                        lru.move_to_end(lid)
                        total_hits += 1
                    else:
                        total_misses += 1
                        batch_misses += 1
                        if len(lru) >= cap:
                            lru.popitem(last=False)
                        lru[lid] = True

        if batch_misses > 0:
            total_stall_us += predict_odirect_stall_us(
                cache_misses=batch_misses,
                leaf_page_bytes=page_bytes,
                nvme_latency_us=nvme_latency_us,
                nvme_bw_gbps=nvme_bw_gbps,
                max_qd=max_qd,
                compute_overlap_us=compute_overlap_us,
            )

    return {
        "total_hits": total_hits,
        "total_misses": total_misses,
        "total_refs": total_refs,
        "total_unique": total_unique,
        "total_bytes_ssd_read": total_misses * page_bytes,
        "total_bytes_unique": total_unique * page_bytes,
        "total_bytes_logical": total_refs * page_bytes,
        "total_unique_leaf_tokens": total_unique * leaf_size,
        "total_stall_us": total_stall_us,
        "page_counts": np.concatenate(page_counts),
        "n_queries": n_queries,
    }


def simulate_ssd_from_leaf_sets(
    n_leaves_per_tree: list[int],
    leaf_size: int,
    page_bytes: int,
    per_query_leaf_sets: list[list[set[int]]],
    *,
    cache_frac: float = 0.10,
    batch_size: int = 1,
    attended_tokens_per_query: list[int] | None = None,
    nvme_latency_us: float = 80.0,
    nvme_bw_gbps: float = 6.0,
    max_qd: int = 32,
    compute_overlap_us: float = 50.0,
) -> dict:
    """Lightweight leaf-ID-only SSD LRU simulator with TieredLeafStore-equivalent eviction semantics."""
    _validate_sim_params(cache_frac, batch_size)
    if attended_tokens_per_query is not None and len(attended_tokens_per_query) != len(per_query_leaf_sets):
        raise ValueError("attended_tokens_per_query length must match per_query_leaf_sets")

    raw = _simulate_leaf_sets_raw(
        n_leaves_per_tree,
        leaf_size,
        page_bytes,
        per_query_leaf_sets,
        cache_frac=cache_frac,
        batch_size=batch_size,
        nvme_latency_us=nvme_latency_us,
        nvme_bw_gbps=nvme_bw_gbps,
        max_qd=max_qd,
        compute_overlap_us=compute_overlap_us,
    )
    attended = None if attended_tokens_per_query is None else int(sum(attended_tokens_per_query))
    return _assemble_ssd_summary(
        total_hits=raw["total_hits"],
        total_misses=raw["total_misses"],
        total_refs=raw["total_refs"],
        total_unique=raw["total_unique"],
        total_bytes_ssd_read=raw["total_bytes_ssd_read"],
        total_bytes_unique=raw["total_bytes_unique"],
        total_bytes_logical=raw["total_bytes_logical"],
        total_unique_leaf_tokens=raw["total_unique_leaf_tokens"],
        total_stall_us=raw["total_stall_us"],
        page_counts=raw["page_counts"],
        attended_tokens=attended,
        cache_frac=cache_frac,
        batch_size=batch_size,
        n_queries=raw["n_queries"],
    )


def simulate_ssd_windows(
    windows: list[tuple[list[int], int, int, list[list[set[int]]]]],
    *,
    cache_frac: float = 0.10,
    batch_size: int = 1,
    attended_tokens_per_window: list[list[int]] | None = None,
    nvme_latency_us: float = 80.0,
    nvme_bw_gbps: float = 6.0,
    max_qd: int = 32,
    compute_overlap_us: float = 50.0,
) -> dict:
    """Runs `simulate_ssd_from_leaf_sets` per context window (resetting LRU per window) and aggregates totals."""
    _validate_sim_params(cache_frac, batch_size)
    if not windows:
        return _assemble_ssd_summary(
            total_hits=0,
            total_misses=0,
            total_refs=0,
            total_unique=0,
            total_bytes_ssd_read=0,
            total_bytes_unique=0,
            total_bytes_logical=0,
            total_unique_leaf_tokens=0,
            total_stall_us=0.0,
            page_counts=np.zeros(0, dtype=np.int64),
            attended_tokens=None,
            cache_frac=cache_frac,
            batch_size=batch_size,
            n_queries=0,
        )
    if attended_tokens_per_window is not None and len(attended_tokens_per_window) != len(windows):
        raise ValueError("attended_tokens_per_window length must match windows")

    raws = []
    for idx, (n_leaves_per_tree, leaf_size, page_bytes, q_leaf_sets) in enumerate(windows):
        if attended_tokens_per_window is not None and len(attended_tokens_per_window[idx]) != len(q_leaf_sets):
            raise ValueError(f"window {idx} attended_tokens length mismatch")
        raws.append(
            _simulate_leaf_sets_raw(
                n_leaves_per_tree,
                leaf_size,
                page_bytes,
                q_leaf_sets,
                cache_frac=cache_frac,
                batch_size=batch_size,
                nvme_latency_us=nvme_latency_us,
                nvme_bw_gbps=nvme_bw_gbps,
                max_qd=max_qd,
                compute_overlap_us=compute_overlap_us,
            )
        )

    attended = (
        None
        if attended_tokens_per_window is None
        else int(sum(tok for w_toks in attended_tokens_per_window for tok in w_toks))
    )
    return _assemble_ssd_summary(
        total_hits=sum(r["total_hits"] for r in raws),
        total_misses=sum(r["total_misses"] for r in raws),
        total_refs=sum(r["total_refs"] for r in raws),
        total_unique=sum(r["total_unique"] for r in raws),
        total_bytes_ssd_read=sum(r["total_bytes_ssd_read"] for r in raws),
        total_bytes_unique=sum(r["total_bytes_unique"] for r in raws),
        total_bytes_logical=sum(r["total_bytes_logical"] for r in raws),
        total_unique_leaf_tokens=sum(r["total_unique_leaf_tokens"] for r in raws),
        total_stall_us=sum(r["total_stall_us"] for r in raws),
        page_counts=np.concatenate([r["page_counts"] for r in raws]),
        attended_tokens=attended,
        cache_frac=cache_frac,
        batch_size=batch_size,
        n_queries=sum(r["n_queries"] for r in raws),
    )


__all__ = [
    "attention_mass_recall_from_logits",
    "compute_attention_mass_recall",
    "compute_cross_pass_novelty",
    "gini_coefficient",
    "predict_odirect_stall_us",
    "simulate_ssd_from_leaf_sets",
    "simulate_ssd_leaf_stream",
    "simulate_ssd_windows",
    "summarize_mass_recall_rows",
]
