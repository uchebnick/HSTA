"""SSD-ready paged leaf storage and page-table indirection for gtree (gtree.leaf_store).

Design goal:
  - Tree internal levels (mean_k, mean_v, count, radius, var_k) are compact (~N/leaf nodes) and stay
    permanently resident in fast memory (VRAM on GPU, RAM on CPU).
  - Leaf payloads (keys [H, L, leaf, D], values [H, L, leaf, Dv], tok [H, L, leaf]) can grow to tens
    of GB at 1M+ tokens and will live on NVMe/SSD in future deployments.
  - Between Block 1 (tree traversal) and Block 2 (segment/leaf worker), Stage 1.5 resolves the
    unique leaf IDs requested by a query chunk through a LeafStore:
        unique_leaves -> PageView (resident contiguous pages + page_table[h, leaf_id] -> slot)

Today:
  - ResidentLeafStore provides a zero-copy PageView directly over VRAM/RAM tensors (in leaf layout,
    whole pages are a direct view; token layout falls back cleanly to a materialized paged view or
    indexed gather).
Future:
  - TieredLeafStore maintains an LRU page cache in VRAM/RAM backed by an external block/SSD loader
    callback (e.g. mmap / io_uring / GPUDirect Storage), fetching only cache-missed unique leaves
    and recording hit/miss + SSD read-byte telemetry.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Callable

import torch

from .tree import GTree


@dataclass
class PageIOStats:
    """Telemetry for Stage 1.5 (leaf page resolution / prefetch)."""

    total_leaf_refs: int = 0       # total (h, c, slot) active leaf references in the chunk
    unique_leaves: int = 0         # deduplicated (h, leaf_id) pages touched by the chunk
    cache_hits: int = 0            # pages already resident in fast tier (VRAM/RAM)
    cache_misses: int = 0          # pages fetched from backing tier (RAM/SSD)
    bytes_logical: int = 0         # bytes if every query read its leaves independently
    bytes_unique: int = 0          # bytes of unique pages touched (after deduplication)
    bytes_ssd_read: int = 0        # bytes actually fetched from backing tier (0 for ResidentLeafStore)

    @property
    def reuse_factor(self) -> float:
        """Average number of query rows sharing each unique leaf page in the chunk."""
        return self.total_leaf_refs / max(1, self.unique_leaves)

    @property
    def hit_rate(self) -> float:
        total = self.cache_hits + self.cache_misses
        return 1.0 if total == 0 else self.cache_hits / total


@dataclass
class LeafPageView:
    """Resident leaf pages handed from Stage 1.5 to Block 2 (Leaf Worker).

    For a leaf-layout ResidentLeafStore (is_contiguous_pages=True):
      - keys_pages: [H, n_pages, leaf, D] view (whole pages) + optional tail_keys [H, t, D]
      - values_pages: [H, n_pages, leaf, Dv] view + optional tail_values [H, t, Dv]
      - page_table: None (identity mapping: leaf_id -> page slot) or [H, L] int32 slot table
      - valid_mask: [H, L, leaf] bool (True where slot holds a real token, i.e., tok >= 0)
    For a token-layout tree (is_contiguous_pages=False):
      - keys_flat: [H, N, D], values_flat: [H, N, Dv], tok: [H, L, leaf] int64 (-1 on padding).
    """

    leaf_size: int
    n_leaves: int
    n_tokens: int
    is_contiguous_pages: bool
    keys_pages: torch.Tensor | None      # [H, full_pages, leaf, D] or [H, n_slots, leaf, D]
    values_pages: torch.Tensor | None    # [H, full_pages, leaf, Dv] or [H, n_slots, leaf, Dv]
    tail_keys: torch.Tensor | None       # [H, tail_len, D] when leaf-layout has partial tail page
    tail_values: torch.Tensor | None     # [H, tail_len, Dv]
    keys_flat: torch.Tensor              # [H, N, D] original reference (for token layout / fallback)
    values_flat: torch.Tensor            # [H, N, Dv]
    tok: torch.Tensor                    # [H, L, leaf] int64 (-1 for padding)
    page_table: torch.Tensor | None = None  # [H, L] int32: leaf_id -> resident slot (None = identity)
    io_stats: PageIOStats = field(default_factory=PageIOStats)


@dataclass
class LeafCSR:
    """Inverted index mapping each unique leaf (per KV head) to the query rows that read it.

    Useful for coalesced SSD prefetch and leaf-centric worker execution where each page is streamed
    once into L2/SMEM and scored against all queries in the chunk that selected it.
    """

    unique_leaves: list[torch.Tensor]    # per head h: [U_h] int32 sorted unique leaf ids
    indptr: list[torch.Tensor]           # per head h: [U_h + 1] int32 CSR offsets
    query_rows: list[torch.Tensor]       # per head h: [nnz_h] int32 query row indices
    beam_slots: list[torch.Tensor]       # per head h: [nnz_h] int32 beam slot indices (for bias lookup)


def deduplicate_leaves(
    leaf_ids: torch.Tensor,
    active: torch.Tensor | None = None,
    build_csr: bool = False,
) -> tuple[list[torch.Tensor], LeafCSR | None, int]:
    """Deduplicates active leaf IDs per KV head across a query chunk.

    Args:
      leaf_ids: [H, C, B] int64/int32 leaf indices selected by Block 1.
      active: optional [H, C, B] bool mask of active leaf slots (None = all active).
      build_csr: when True, also constructs the inverted CSR index (unique_leaf -> (q_row, beam_slot)).

    Returns:
      (unique_per_head, csr_or_none, total_active_refs)
    """
    h, c, b = leaf_ids.shape
    unique_per_head: list[torch.Tensor] = []
    indptrs: list[torch.Tensor] = []
    q_rows_list: list[torch.Tensor] = []
    b_slots_list: list[torch.Tensor] = []
    total_refs = 0

    for hi in range(h):
        ids_h = leaf_ids[hi]  # [C, B]
        if active is not None:
            mask_h = active[hi]
            flat_ids = ids_h[mask_h]
        else:
            mask_h = None
            flat_ids = ids_h.reshape(-1)
        n_refs = int(flat_ids.numel())
        total_refs += n_refs
        if n_refs == 0:
            empty_i32 = torch.empty(0, dtype=torch.int32, device=leaf_ids.device)
            unique_per_head.append(empty_i32)
            if build_csr:
                indptrs.append(torch.zeros(1, dtype=torch.int32, device=leaf_ids.device))
                q_rows_list.append(empty_i32)
                b_slots_list.append(empty_i32)
            continue

        if not build_csr:
            uniq = torch.unique(flat_ids.to(torch.int32), sorted=True)
            unique_per_head.append(uniq)
            continue

        if mask_h is not None:
            nz = mask_h.nonzero(as_tuple=False)
            qr = nz[:, 0].to(torch.int32)
            bs = nz[:, 1].to(torch.int32)
        else:
            qr = torch.arange(c, dtype=torch.int32, device=leaf_ids.device)[:, None].expand(c, b).reshape(-1)
            bs = torch.arange(b, dtype=torch.int32, device=leaf_ids.device)[None, :].expand(c, b).reshape(-1)

        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order].to(torch.int32)
        uniq, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
        indptr = torch.zeros(uniq.numel() + 1, dtype=torch.int32, device=leaf_ids.device)
        indptr[1:] = torch.cumsum(counts, dim=0, dtype=torch.int32)
        unique_per_head.append(uniq)
        indptrs.append(indptr)
        q_rows_list.append(qr[order])
        b_slots_list.append(bs[order])

    csr = LeafCSR(unique_per_head, indptrs, q_rows_list, b_slots_list) if build_csr else None
    return unique_per_head, csr, total_refs


class LeafStore:
    """Abstract paged leaf store separating tree metadata from leaf KV payloads."""

    def resolve(
        self,
        leaf_ids: torch.Tensor,
        active: torch.Tensor | None = None,
        collect_stats: bool = False,
    ) -> LeafPageView:
        raise NotImplementedError

    def page_bytes(self) -> int:
        raise NotImplementedError


class ResidentLeafStore(LeafStore):
    """Zero-copy leaf store when leaves already live in VRAM or host RAM (current default)."""

    def __init__(self, tree: GTree):
        self.tree = tree
        self.leaf_size = int(tree.leaf)
        self.n_tokens = int(tree.n_tokens)
        self.n_leaves = int(tree.levels[0].count.shape[1])
        self.h = int(tree.n_kv)
        self.d = int(tree.keys.shape[-1])
        self.dv = int(tree.values.shape[-1])
        self.elem_bytes = int(tree.keys.element_size())
        self.val_elem_bytes = int(tree.values.element_size())
        self.is_leaf_layout = tree.order is not None

        if self.is_leaf_layout:
            full = self.n_tokens // self.leaf_size
            self._full_pages = full
            if full > 0:
                self._keys_pages = tree.keys[:, : full * self.leaf_size].view(self.h, full, self.leaf_size, self.d)
                self._values_pages = tree.values[:, : full * self.leaf_size].view(self.h, full, self.leaf_size, self.dv)
            else:
                self._keys_pages = None
                self._values_pages = None
            rem = self.n_tokens - full * self.leaf_size
            if rem > 0:
                self._tail_keys = tree.keys[:, full * self.leaf_size :]
                self._tail_values = tree.values[:, full * self.leaf_size :]
            else:
                self._tail_keys = None
                self._tail_values = None
        else:
            self._full_pages = 0
            self._keys_pages = None
            self._values_pages = None
            self._tail_keys = None
            self._tail_values = None

    def page_bytes(self) -> int:
        return self.leaf_size * (self.d * self.elem_bytes + self.dv * self.val_elem_bytes)

    def resolve(
        self,
        leaf_ids: torch.Tensor,
        active: torch.Tensor | None = None,
        collect_stats: bool = False,
    ) -> LeafPageView:
        stats = PageIOStats()
        if collect_stats:
            uniq_list, _, total_refs = deduplicate_leaves(leaf_ids, active=active, build_csr=False)
            n_uniq = sum(int(u.numel()) for u in uniq_list)
            pb = self.page_bytes()
            stats = PageIOStats(
                total_leaf_refs=total_refs,
                unique_leaves=n_uniq,
                cache_hits=n_uniq,
                cache_misses=0,
                bytes_logical=total_refs * pb,
                bytes_unique=n_uniq * pb,
                bytes_ssd_read=0,
            )

        return LeafPageView(
            leaf_size=self.leaf_size,
            n_leaves=self.n_leaves,
            n_tokens=self.n_tokens,
            is_contiguous_pages=self.is_leaf_layout and self._full_pages > 0,
            keys_pages=self._keys_pages,
            values_pages=self._values_pages,
            tail_keys=self._tail_keys,
            tail_values=self._tail_values,
            keys_flat=self.tree.keys,
            values_flat=self.tree.values,
            tok=self.tree.levels[0].tok,
            page_table=None,
            io_stats=stats,
        )


class TieredLeafStore(LeafStore):
    """SSD-ready tiered leaf store with an LRU resident page cache and pluggable backing loader.

    Keeps `cache_pages_per_head` contiguous leaf slots in fast memory (VRAM/RAM) per KV head and
    maps `leaf_id -> cache_slot` via `page_table [H, L] int32`. When a chunk requests leaves not in
    the cache, `fetch_fn(head, missing_leaf_ids)` loads them (from NVMe/mmap/host pinned RAM) into
    evicted LRU slots.

    Can be tested immediately in-memory using `TieredLeafStore.from_tree(tree, cache_pages_per_head=...)`
    to simulate SSD cache hit rates, eviction pressure, and I/O byte accounting before NVMe wiring.
    """

    def __init__(
        self,
        n_kv: int,
        n_leaves: int,
        n_tokens: int,
        leaf_size: int,
        d: int,
        dv: int,
        tok: torch.Tensor,
        fetch_fn: Callable[[int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
        cache_pages_per_head: int,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cpu",
    ):
        if cache_pages_per_head < 1:
            raise ValueError("cache_pages_per_head must be at least 1")
        self.h = int(n_kv)
        self.n_leaves = int(n_leaves)
        self.n_tokens = int(n_tokens)
        self.leaf_size = int(leaf_size)
        self.d = int(d)
        self.dv = int(dv)
        self.tok = tok.to(device)
        self.fetch_fn = fetch_fn
        self.cap = min(int(cache_pages_per_head), self.n_leaves)
        self.dtype = dtype
        self.device = torch.device(device)

        self.keys_cache = torch.zeros((self.h, self.cap, self.leaf_size, self.d), dtype=dtype, device=self.device)
        self.values_cache = torch.zeros((self.h, self.cap, self.leaf_size, self.dv), dtype=dtype, device=self.device)
        self.page_table = torch.full((self.h, self.n_leaves), -1, dtype=torch.int32, device=self.device)
        # Per-head LRU: leaf_id -> cache_slot
        self._lru: list[OrderedDict[int, int]] = [OrderedDict() for _ in range(self.h)]
        self._free_slots: list[list[int]] = [list(range(self.cap - 1, -1, -1)) for _ in range(self.h)]
        self.cumulative_stats = PageIOStats()

    @classmethod
    def from_tree(cls, tree: GTree, cache_pages_per_head: int, device: torch.device | str | None = None) -> "TieredLeafStore":
        """Creates a simulated SSD-backed TieredLeafStore from an in-memory GTree (for testing & profiling)."""
        dev = tree.keys.device if device is None else torch.device(device)
        tok = tree.levels[0].tok.detach().cpu()
        k_host = tree.keys.detach().cpu()
        v_host = tree.values.detach().cpu()
        leaf_size = int(tree.leaf)
        d = int(k_host.shape[-1])
        dv = int(v_host.shape[-1])

        def _fetch(head: int, missing_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ids_cpu = missing_ids.to("cpu", dtype=torch.long)
            t_idx = tok[head, ids_cpu]  # [M, leaf]
            valid = t_idx >= 0
            safe = t_idx.clamp_min(0)
            k_pages = k_host[head][safe] * valid[..., None].to(k_host.dtype)
            v_pages = v_host[head][safe] * valid[..., None].to(v_host.dtype)
            return k_pages.to(dev), v_pages.to(dev)

        return cls(
            n_kv=tree.n_kv,
            n_leaves=tree.levels[0].count.shape[1],
            n_tokens=tree.n_tokens,
            leaf_size=leaf_size,
            d=d,
            dv=dv,
            tok=tree.levels[0].tok,
            fetch_fn=_fetch,
            cache_pages_per_head=cache_pages_per_head,
            dtype=tree.keys.dtype,
            device=dev,
        )

    def page_bytes(self) -> int:
        eb = torch.empty((), dtype=self.dtype).element_size()
        return self.leaf_size * (self.d + self.dv) * eb

    def resolve(
        self,
        leaf_ids: torch.Tensor,
        active: torch.Tensor | None = None,
        collect_stats: bool = True,
    ) -> LeafPageView:
        uniq_list, _, total_refs = deduplicate_leaves(leaf_ids, active=active, build_csr=False)
        hits = 0
        misses = 0

        for hi, uniq in enumerate(uniq_list):
            if uniq.numel() > self.cap:
                raise RuntimeError(
                    f"Head {hi} chunk needs {int(uniq.numel())} unique leaves, exceeding cache capacity {self.cap}"
                )
            lru = self._lru[hi]
            free = self._free_slots[hi]
            need_list = [int(x) for x in uniq.tolist()]
            need_set = set(need_list)
            missing: list[int] = []
            for lid in need_list:
                if lid in lru:
                    lru.move_to_end(lid)
                    hits += 1
                else:
                    missing.append(lid)
                    misses += 1

            if missing:
                miss_t = torch.tensor(missing, dtype=torch.int32, device=self.device)
                k_new, v_new = self.fetch_fn(hi, miss_t)
                slots_assigned: list[int] = []
                for lid in missing:
                    if free:
                        slot = free.pop()
                    else:
                        # Evict least-recently-used leaf not needed in the current chunk
                        evicted_lid = None
                        for cand_lid in lru:
                            if cand_lid not in need_set:
                                evicted_lid = cand_lid
                                break
                        if evicted_lid is None:
                            raise RuntimeError("No evictable slot available in TieredLeafStore")
                        slot = lru.pop(evicted_lid)
                        self.page_table[hi, evicted_lid] = -1
                    lru[lid] = slot
                    self.page_table[hi, lid] = slot
                    slots_assigned.append(slot)
                slot_t = torch.tensor(slots_assigned, dtype=torch.long, device=self.device)
                self.keys_cache[hi, slot_t] = k_new.to(dtype=self.dtype, device=self.device)
                self.values_cache[hi, slot_t] = v_new.to(dtype=self.dtype, device=self.device)

        pb = self.page_bytes()
        n_uniq = hits + misses
        stats = PageIOStats(
            total_leaf_refs=total_refs,
            unique_leaves=n_uniq,
            cache_hits=hits,
            cache_misses=misses,
            bytes_logical=total_refs * pb,
            bytes_unique=n_uniq * pb,
            bytes_ssd_read=misses * pb,
        )
        if collect_stats:
            self.cumulative_stats.total_leaf_refs += stats.total_leaf_refs
            self.cumulative_stats.unique_leaves += stats.unique_leaves
            self.cumulative_stats.cache_hits += stats.cache_hits
            self.cumulative_stats.cache_misses += stats.cache_misses
            self.cumulative_stats.bytes_logical += stats.bytes_logical
            self.cumulative_stats.bytes_unique += stats.bytes_unique
            self.cumulative_stats.bytes_ssd_read += stats.bytes_ssd_read

        return LeafPageView(
            leaf_size=self.leaf_size,
            n_leaves=self.n_leaves,
            n_tokens=self.n_tokens,
            is_contiguous_pages=True,
            keys_pages=self.keys_cache,
            values_pages=self.values_cache,
            tail_keys=None,
            tail_values=None,
            keys_flat=self.keys_cache.reshape(self.h, -1, self.d),
            values_flat=self.values_cache.reshape(self.h, -1, self.dv),
            tok=self.tok,
            page_table=self.page_table,
            io_stats=stats,
        )
