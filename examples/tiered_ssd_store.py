"""Tiered SSD/RAM leaf paging simulation & GPU resource accounting with HSTA."""

from __future__ import annotations

import torch

import hsta


def main() -> None:
    torch.manual_seed(7)
    h, n, d = 2, 16384, 128
    # Build clustered keys so queries naturally span distinct leaves across chunks
    n_clusters = 128
    centers = torch.randn(h, n_clusters, d)
    assign = torch.randint(0, n_clusters, (h, n))
    keys = torch.gather(centers, 1, assign.unsqueeze(-1).expand(-1, -1, d)) + 0.3 * torch.randn(h, n, d)
    values = torch.randn(h, n, d)
    tree = hsta.to_leaf_layout(hsta.build_tree(keys, values, leaf=64, fanout=16))

    beams = hsta.parse_hsta("hsta:4,8").resolve(tree)
    store = hsta.TieredLeafStore.from_tree(tree, cache_pages_per_head=192)

    # Stream 4 query chunks sequentially through the LRU page table via split_hsta_attend
    for chunk_idx in range(4):
        idx = torch.randint(0, n_clusters, (h, 64))
        q_chunk = torch.gather(centers, 1, idx.unsqueeze(-1).expand(-1, -1, d)) + 0.2 * torch.randn(h, 64, d)
        info: dict = {}
        _out, _scored, _exact, _sets = hsta.split_hsta_attend(
            q_chunk, tree, beams, chunk=32, info=info, leaf_store=store, collect_io_stats=True
        )
        st = info["io_stats"]
        print(
            f"[Chunk {chunk_idx}] unique_leaves={st.unique_leaves} hits={st.cache_hits} misses={st.cache_misses} "
            f"hit_rate={st.hit_rate*100:.1f}% reuse={st.reuse_factor:.2f}x ssd_read={st.bytes_ssd_read/1024:.1f} KiB"
        )

    # Inspect analytical RTX 6000 Ada (sm_89) warp, SMEM, and memory-tier resource report
    report = hsta.analyze_resources(tree, beams, c_rows=256, arch="sm_89")
    print("\n" + report.format_table())


if __name__ == "__main__":
    main()
