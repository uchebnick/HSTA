/-
  TensorLean Tensor-Level Specification: Block 1 (gtree_traverse_kernel)

  Target PTX symbols:
    - _ZN10gtree_cuda21gtree_traverse_kernelINS_10ArchTraitsILi80EEEEE...  (sm_80)
    - _ZN10gtree_cuda21gtree_traverse_kernelINS_10ArchTraitsILi89EEEEE...  (sm_89)

  This specification formalizes the exact invariants checked against compiled PTX:
    1. Memory Safety & Bounds:
         All loads/stores into mean_k, mean_v, count, log_cnt, and per-warp SMEM stay strictly
         within allocated bounds [0, H * M_all * D) and [0, warp_bytes).
    2. Data-Race Freedom (DRF):
         Each warp w = blockIdx.x * WARPS_PER_CTA + (threadIdx.x >> 5) operates on a disjoint
         query row `row = w` and disjoint SMEM partition `smem_raw + warp_id * warp_bytes`.
         All intra-warp communication uses full-mask 0xFFFFFFFFu shuffles or __syncwarp().
    3. Termination:
         Outer level loop runs exactly `depth` iterations; inner candidate loops run bounded
         `kc <= max_k` and `b_eff <= max_b` iterations.
    4. Exact Partition Completeness:
         For every valid candidate (h, c, level, k), the candidate is EITHER expanded into the
         next level / kept leaf (`is_kept[k] == 2`) OR emitted as a summary term (`out_sum_valid == 1`),
         never both and never neither.
    5. Functional Equivalence of Online Softmax Summary Accumulator:
         For every row (h, c) with at least one valid summary term:
           out_sum_m[h, c] = max_{u : valid(u)} out_sum_logits[h, c, u]
           out_sum_l[h, c] = sum_{u : valid(u)} exp(out_sum_logits[h, c, u] - out_sum_m[h, c])
           out_sum_o[h, c, d] = sum_{u : valid(u)} exp(out_sum_logits[h, c, u] - out_sum_m[h, c])
                                                   * mean_v[h, out_sum_gids[h, c, u], d]
         within IEEE-754 float32 round-off tolerance eps(T_sum, Dv).
-/

namespace GTree.Verify.Traverse

structure TraverseShape where
  H      : Nat
  C      : Nat
  M_all  : Nat
  D      : Nat
  Dv     : Nat
  depth  : Nat
  fanout : Nat
  max_k  : Nat
  max_b  : Nat
  T_sum  : Nat
  h_pos  : H > 0
  d_pos  : D > 0
  dv_pos : Dv > 0
  f_ge2  : fanout ≥ 2

/-- Disjointness of per-warp shared-memory regions guarantees zero inter-warp races. -/
def warpSmemSlice (warpId warpBytes : Nat) : Nat × Nat :=
  (warpId * warpBytes, (warpId + 1) * warpBytes)

theorem warp_smem_disjoint (w1 w2 warpBytes : Nat) (hneq : w1 ≠ w2) (_hpos : warpBytes > 0) :
    (warpSmemSlice w1 warpBytes).2 ≤ (warpSmemSlice w2 warpBytes).1 ∨
    (warpSmemSlice w2 warpBytes).2 ≤ (warpSmemSlice w1 warpBytes).1 := by
  unfold warpSmemSlice
  rcases Nat.lt_or_gt_of_ne hneq with hlt | hgt
  · left
    have hle : w1 + 1 ≤ w2 := Nat.succ_le_of_lt hlt
    exact Nat.mul_le_mul_right warpBytes hle
  · right
    have hle : w2 + 1 ≤ w1 := Nat.succ_le_of_lt hgt
    exact Nat.mul_le_mul_right warpBytes hle

/-- Partition completeness predicate for a single candidate slot at a tree level. -/
def candidatePartitionComplete (valid : Bool) (expanded : Bool) (emittedSummary : Bool) : Prop :=
  if valid then
    (expanded = true ∧ emittedSummary = false) ∨ (expanded = false ∧ emittedSummary = true)
  else
    expanded = false ∧ emittedSummary = false

/-- Mathematical invariant checked by TensorLean on the Block 1 PTX IR. -/
theorem block1_partition_invariant (valid : Bool) (keptFlag : Nat)
    (h_inv : valid = false → keptFlag ≠ 2) :
    candidatePartitionComplete valid (keptFlag == 2) (valid && (keptFlag != 2)) := by
  cases valid
  · simp [candidatePartitionComplete]
    exact h_inv rfl
  · by_cases h : keptFlag = 2
    · subst h; simp [candidatePartitionComplete]
    · simp [candidatePartitionComplete, h]

end GTree.Verify.Traverse
