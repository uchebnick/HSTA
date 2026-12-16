"""Quickstart: HSTA exact recovery, sparse readout, and Fix A/B summary corrections."""

from __future__ import annotations

import math
import torch

import hsta


def exact_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    scale = k.shape[-1] ** -0.5
    w = torch.softmax((q.float() @ k.transpose(-1, -2).float()) * scale, dim=-1)
    return w @ v.float()


def main() -> None:
    torch.manual_seed(0)
    h, n, d = 2, 4096, 64
    # Clustered keys + correlated values (typical of transformer KV caches)
    n_clusters = 64
    centers = torch.randn(h, n_clusters, d) * 1.4
    assign = torch.randint(0, n_clusters, (h, n))
    keys = torch.gather(centers, 1, assign.unsqueeze(-1).expand(-1, -1, d)) + 0.35 * torch.randn(h, n, d)
    values = 0.8 * keys + 0.2 * torch.randn(h, n, d)
    q = (centers[:, :16] + 0.2 * torch.randn(h, 16, d)).detach().requires_grad_(True)

    # 1. Build tree once per context with Fix A variance & rank-8 Fix B statistics
    tree = hsta.build_tree(keys, values, leaf=64, fanout=16, var=True, vcorr_rank=8)
    tree = hsta.to_leaf_layout(tree)

    ref = exact_attention(q.detach(), keys, values)

    # 2. Exact recovery on full beams (S = empty)
    out_full, _, exact_full, _ = hsta.hsta_attend(q.detach(), tree, tree.full_beams(), impl="gather")
    full_diff = (out_full - ref).abs().max().item()
    print(f"[Full beams] max |HSTA - Exact| = {full_diff:.2e} (exact tokens read = {int(exact_full.float().mean())})")

    # 3. Sparse read (~10% tokens) comparing plain vs Fix A+B
    beams = hsta.parse_hsta("hsta:auto:0.1").resolve(tree)
    out_base, scored, exact, _ = hsta.hsta_attend(q, tree, beams, impl="sdpa")
    out_ab, _, exact_ab, _ = hsta.hsta_attend(
        q,
        tree,
        beams,
        impl="sdpa",
        opts=hsta.HSTAOpts(jensen_logits=True, jensen_select=True, vcorr_rank=8),
    )

    def rel_err(o: torch.Tensor) -> float:
        return ((o - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-8)).mean().item()

    print(
        f"[Sparse ~10%] base rel_err={rel_err(out_base):.4f} | Fix A+B rel_err={rel_err(out_ab):.4f} "
        f"(scored={float(scored.float().mean()):.1f}, exact={float(exact_ab.float().mean()):.1f}/{n})"
    )

    # 4. End-to-end gradients back to query q
    loss = out_ab.pow(2).mean()
    loss.backward()
    print(f"[Backward] ||grad_q|| = {q.grad.norm().item():.4e} (scale={1/math.sqrt(d):.4f})")


if __name__ == "__main__":
    main()
