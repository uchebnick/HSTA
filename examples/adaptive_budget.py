"""Differentiable adaptive read budget (hsta:head:B0) training step example."""

from __future__ import annotations

import torch

import hsta


def main() -> None:
    torch.manual_seed(42)
    h, n, d = 2, 4096, 64
    keys = torch.randn(h, n, d)
    values = torch.randn(h, n, d)
    tree = hsta.to_leaf_layout(hsta.build_tree(keys, values, leaf=64, fanout=16))

    spec = hsta.parse_hsta("hsta:head:128")  # B(N) = 128 * max(1, log2(N / 2048)) = 128 at N=4096
    beams = spec.resolve(tree)
    base_budget = hsta.log_budget(n, *spec.head)

    # Learned per-(KV-head) budget head (zero-initialized -> starts at base_budget)
    w = torch.zeros(h, d, requires_grad=True)
    b = torch.zeros(h, requires_grad=True)
    q = torch.randn(h, 24, d, requires_grad=True)

    # Soft gates during training (temp=1.0) + requested-leaf budget regularization
    k_real, budget = hsta.head_rows(q, w, b, base_budget, tree.leaf)
    pen_k = hsta.head_penalty_leaves(q, w, b, base_budget, tree.leaf)
    rb = hsta.RowBudget(k_real=k_real, budget=budget, pen_k=pen_k, temp=1.0)
    out, scored, exact, _ = hsta.hsta_attend(q, tree, beams, impl="pages", budget=rb)

    task_loss = out.pow(2).mean()
    req_ratio = (pen_k.clamp(1.0, float(beams[-1])) * tree.leaf) / base_budget
    reg_loss = hsta.read_penalty(req_ratio, mode="log")
    total_loss = task_loss + 0.05 * reg_loss
    total_loss.backward()

    print(f"base_budget={base_budget:.1f} tok | mean exact={exact.float().mean():.1f} | scored={scored.float().mean():.1f}")
    print(f"grad norms: w={w.grad.norm():.6f}, b={b.grad.norm():.6f}, q={q.grad.norm():.6f}")


if __name__ == "__main__":
    main()
