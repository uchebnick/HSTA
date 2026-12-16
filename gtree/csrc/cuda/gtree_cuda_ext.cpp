#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <tuple>
#include <vector>

#include "../common/gtree_types.h"
#include "common/gtree_cuda_launch.h"

namespace {

int32_t torch_dtype_code(at::ScalarType st) {
    if (st == at::kFloat) return GTREE_F32;
    if (st == at::kHalf)  return GTREE_F16;
    if (st == at::kBFloat16) return GTREE_BF16;
    TORCH_CHECK(false, "Unsupported KV dtype for gtree CUDA backend");
}

int detect_sm_target(int device_idx) {
    cudaDeviceProp* prop = at::cuda::getDeviceProperties(device_idx);
    int sm = prop->major * 10 + prop->minor;
    // sm_86 (RTX 3090/A10/A40/A6000), sm_87 (Orin), sm_89 (Ada) have a 100 KB SMEM limit -> profile 89 (4 warps/CTA).
    // sm_80 (A100, 164 KB SMEM) and sm_90+ (Hopper/Blackwell, >=228 KB SMEM) -> profile 80 (8 warps/CTA).
    if (sm == 86 || sm == 87 || sm == 89) {
        return 89;
    }
    return 80;
}

void check_cuda_tensor(
    const torch::Tensor& t,
    const char* name,
    const c10::Device& dev,
    int64_t expected_dim,
    at::ScalarType expected_dtype
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as query");
    TORCH_CHECK(t.dim() == expected_dim, name, " must have ", expected_dim, " dims, got ", t.dim());
    TORCH_CHECK(t.scalar_type() == expected_dtype, name, " has unexpected scalar_type ", t.scalar_type());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

int32_t check_cuda_query_tensor(
    const torch::Tensor& t,
    const char* name,
    const c10::Device& dev,
    int64_t expected_dim
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as query");
    TORCH_CHECK(t.dim() == expected_dim, name, " must have ", expected_dim, " dims, got ", t.dim());
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    return torch_dtype_code(t.scalar_type());
}

void check_inner_contig_kv_3d(
    const torch::Tensor& t,
    const char* name,
    const c10::Device& dev
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as query");
    TORCH_CHECK(t.dim() == 3, name, " must be 3D [H, N, D], got ", t.dim(), "D");
    (void)torch_dtype_code(t.scalar_type());
    const bool inner_ok = (t.stride(2) == 1) &&
                          (t.size(1) <= 1 || t.stride(1) == t.size(2)) &&
                          (t.size(0) <= 1 || t.stride(0) > 0);
    TORCH_CHECK(inner_ok, name, " must be contiguous in inner dims (N, D) with positive head stride");
}

void check_inner_contig_kv_4d(
    const torch::Tensor& t,
    const char* name,
    const c10::Device& dev,
    at::ScalarType expected_dtype
) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.device() == dev, name, " must be on the same CUDA device as query");
    TORCH_CHECK(t.dim() == 4, name, " must be 4D [H, P, leaf, D], got ", t.dim(), "D");
    TORCH_CHECK(t.scalar_type() == expected_dtype, name, " dtype must match flat KV tensor");
    const bool inner_ok = (t.stride(3) == 1) &&
                          (t.size(2) <= 1 || t.stride(2) == t.size(3)) &&
                          (t.size(1) <= 1 || t.stride(1) == t.size(2) * t.size(3)) &&
                          (t.size(0) <= 1 || t.stride(0) > 0);
    TORCH_CHECK(inner_ok, name, " must be contiguous in inner dims (P, leaf, D) with positive head stride");
}

GTreeMetaDesc make_meta_desc(
    const torch::Tensor& mean_k,
    const torch::Tensor& mean_v,
    const torch::Tensor& count,
    const torch::Tensor& log_cnt,
    const c10::optional<torch::Tensor>& radius,
    const c10::optional<torch::Tensor>& var_k,
    const torch::Tensor& level_offsets,
    const torch::Tensor& level_sizes,
    const torch::Tensor& beams,
    int64_t fanout,
    int64_t leaf_size
) {
    TORCH_CHECK(mean_k.is_cuda(), "mean_k must be a CUDA tensor");
    const auto dev = mean_k.device();
    check_cuda_tensor(mean_k, "mean_k", dev, 3, torch::kFloat);
    check_cuda_tensor(mean_v, "mean_v", dev, 3, torch::kFloat);
    check_cuda_tensor(count, "count", dev, 2, torch::kInt);
    check_cuda_tensor(log_cnt, "log_cnt", dev, 2, torch::kFloat);
    check_cuda_tensor(level_offsets, "level_offsets", dev, 1, torch::kInt);
    check_cuda_tensor(level_sizes, "level_sizes", dev, 1, torch::kInt);
    check_cuda_tensor(beams, "beams", dev, 1, torch::kInt);
    TORCH_CHECK(
        mean_v.size(0) == mean_k.size(0) && mean_v.size(1) == mean_k.size(1),
        "mean_v [H, M_all, Dv] must match mean_k [H, M_all, D] on H and M_all"
    );
    TORCH_CHECK(
        count.size(0) == mean_k.size(0) && count.size(1) == mean_k.size(1) &&
        log_cnt.size(0) == mean_k.size(0) && log_cnt.size(1) == mean_k.size(1),
        "count and log_cnt must match [H, M_all]"
    );
    TORCH_CHECK(
        level_offsets.size(0) > 0 &&
        level_sizes.size(0) == level_offsets.size(0) &&
        beams.size(0) == level_offsets.size(0),
        "level_offsets, level_sizes, and beams must share non-zero length depth"
    );
    if (radius.has_value() && radius->numel() > 0) {
        check_cuda_tensor(*radius, "radius", dev, 2, torch::kFloat);
        TORCH_CHECK(radius->size(0) == mean_k.size(0) && radius->size(1) == mean_k.size(1), "radius must match [H, M_all]");
    }
    if (var_k.has_value() && var_k->numel() > 0) {
        check_cuda_tensor(*var_k, "var_k", dev, 3, torch::kFloat);
        TORCH_CHECK(var_k->sizes() == mean_k.sizes(), "var_k must match mean_k shape");
    }

    GTreeMetaDesc d{};
    d.mean_k        = mean_k.data_ptr<float>();
    d.mean_v        = mean_v.data_ptr<float>();
    d.count         = count.data_ptr<int32_t>();
    d.log_cnt       = log_cnt.data_ptr<float>();
    d.radius        = (radius.has_value() && radius->numel() > 0) ? radius->data_ptr<float>() : nullptr;
    d.var_k         = (var_k.has_value()  && var_k->numel() > 0)  ? var_k->data_ptr<float>()  : nullptr;
    d.level_offsets = level_offsets.data_ptr<int32_t>();
    d.level_sizes   = level_sizes.data_ptr<int32_t>();
    d.beams         = beams.data_ptr<int32_t>();
    d.H             = static_cast<int32_t>(mean_k.size(0));
    d.M_all         = static_cast<int32_t>(mean_k.size(1));
    d.D             = static_cast<int32_t>(mean_k.size(2));
    d.Dv            = static_cast<int32_t>(mean_v.size(2));
    d.depth         = static_cast<int32_t>(level_offsets.size(0));
    d.fanout        = static_cast<int32_t>(fanout);
    d.leaf_size     = static_cast<int32_t>(leaf_size);
    return d;
}

GTreeLeafPageDesc make_page_desc(
    const c10::optional<torch::Tensor>& keys_pages,
    const c10::optional<torch::Tensor>& values_pages,
    const torch::Tensor& keys_flat,
    const torch::Tensor& values_flat,
    const torch::Tensor& tok,
    const c10::optional<torch::Tensor>& page_table,
    int64_t n_full_pages,
    int64_t leaf_size
) {
    TORCH_CHECK(keys_flat.is_cuda(), "keys_flat must be a CUDA tensor");
    const auto dev = keys_flat.device();
    check_inner_contig_kv_3d(keys_flat, "keys_flat", dev);
    check_inner_contig_kv_3d(values_flat, "values_flat", dev);
    TORCH_CHECK(
        values_flat.size(0) == keys_flat.size(0) && values_flat.size(1) == keys_flat.size(1),
        "values_flat must match keys_flat on [H, N]"
    );
    check_cuda_tensor(tok, "tok", dev, 3, torch::kInt64);
    TORCH_CHECK(tok.size(0) == keys_flat.size(0) && tok.size(2) == leaf_size, "tok shape must be [H, L, leaf_size]");

    const bool has_kp = keys_pages.has_value() && keys_pages->numel() > 0;
    const bool has_vp = values_pages.has_value() && values_pages->numel() > 0;
    if (has_kp) {
        check_inner_contig_kv_4d(*keys_pages, "keys_pages", dev, keys_flat.scalar_type());
        TORCH_CHECK(
            keys_pages->size(0) == keys_flat.size(0) &&
            keys_pages->size(2) == leaf_size &&
            keys_pages->size(3) == keys_flat.size(2),
            "keys_pages shape mismatch"
        );
    }
    if (has_vp) {
        check_inner_contig_kv_4d(*values_pages, "values_pages", dev, values_flat.scalar_type());
        TORCH_CHECK(
            values_pages->size(0) == values_flat.size(0) &&
            values_pages->size(2) == leaf_size &&
            values_pages->size(3) == values_flat.size(2),
            "values_pages shape mismatch"
        );
    }
    const bool has_pt = page_table.has_value() && page_table->numel() > 0;
    if (has_pt) {
        check_cuda_tensor(*page_table, "page_table", dev, 2, torch::kInt);
        TORCH_CHECK(page_table->size(0) == tok.size(0) && page_table->size(1) == tok.size(1), "page_table shape must be [H, L]");
    }

    GTreeLeafPageDesc p{};
    p.keys_pages          = has_kp ? keys_pages->data_ptr() : nullptr;
    p.values_pages        = has_vp ? values_pages->data_ptr() : nullptr;
    p.keys_flat           = keys_flat.data_ptr();
    p.values_flat         = values_flat.data_ptr();
    p.tok                 = tok.data_ptr<int64_t>();
    p.page_table          = has_pt ? page_table->data_ptr<int32_t>() : nullptr;
    p.H                   = static_cast<int32_t>(keys_flat.size(0));
    p.N                   = static_cast<int32_t>(keys_flat.size(1));
    p.L                   = static_cast<int32_t>(tok.size(1));
    p.n_full_pages        = static_cast<int32_t>(n_full_pages);
    p.leaf_size           = static_cast<int32_t>(leaf_size);
    p.D                   = static_cast<int32_t>(keys_flat.size(2));
    p.Dv                  = static_cast<int32_t>(values_flat.size(2));
    p.key_dtype           = torch_dtype_code(keys_flat.scalar_type());
    p.val_dtype           = torch_dtype_code(values_flat.scalar_type());
    p.has_page_table      = has_pt ? 1 : 0;
    p.k_pages_head_stride = (has_kp && keys_pages->size(0) > 1) ? keys_pages->stride(0) : 0;
    p.v_pages_head_stride = (has_vp && values_pages->size(0) > 1) ? values_pages->stride(0) : 0;
    p.k_flat_head_stride  = (keys_flat.size(0) > 1) ? keys_flat.stride(0) : 0;
    p.v_flat_head_stride  = (values_flat.size(0) > 1) ? values_flat.stride(0) : 0;
    return p;
}

}  // namespace

std::vector<torch::Tensor> cuda_traverse_ext(
    torch::Tensor qh,
    c10::optional<torch::Tensor> qlogit,
    torch::Tensor mean_k,
    torch::Tensor mean_v,
    torch::Tensor count,
    torch::Tensor log_cnt,
    c10::optional<torch::Tensor> radius,
    c10::optional<torch::Tensor> var_k,
    torch::Tensor level_offsets,
    torch::Tensor level_sizes,
    torch::Tensor beams,
    int64_t fanout,
    int64_t leaf_size,
    double scale,
    int64_t budget_kind,
    double mass_p,
    c10::optional<torch::Tensor> k_hard,
    bool jensen_sel,
    bool jensen_log,
    bool keep_sets,
    int64_t max_k,
    int64_t max_b,
    int64_t T_sum,
    int64_t T_sets,
    int64_t b_leaf,
    int64_t force_sm
) {
    TORCH_CHECK(qh.is_cuda(), "qh must be a CUDA tensor");
    const auto dev = qh.device();
    const int32_t q_dtype = check_cuda_query_tensor(qh, "qh", dev, 3);
    int32_t ql_dtype = q_dtype;
    if (qlogit.has_value() && qlogit->numel() > 0) {
        ql_dtype = check_cuda_query_tensor(*qlogit, "qlogit", dev, 3);
        TORCH_CHECK(qlogit->sizes() == qh.sizes(), "qlogit shape must match qh");
    }
    if (k_hard.has_value() && k_hard->numel() > 0) {
        check_cuda_tensor(*k_hard, "k_hard", dev, 2, torch::kInt);
        TORCH_CHECK(k_hard->size(0) == qh.size(0) && k_hard->size(1) == qh.size(1), "k_hard shape must match [H, C]");
    }
    TORCH_CHECK(budget_kind != GTREE_BUDGET_HEAD || (k_hard.has_value() && k_hard->numel() > 0),
                "GTREE_BUDGET_HEAD requires k_hard");
    TORCH_CHECK(max_k >= 1 && max_b >= 1 && b_leaf >= 1 && T_sum >= 1,
                "max_k, max_b, b_leaf, and T_sum must be >= 1");

    const at::cuda::OptionalCUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream();
    int sm = (force_sm == 80 || force_sm == 89) ? static_cast<int>(force_sm) : detect_sm_target(qh.get_device());

    const int64_t H  = qh.size(0);
    const int64_t C  = qh.size(1);
    GTreeMetaDesc meta = make_meta_desc(mean_k, mean_v, count, log_cnt, radius, var_k, level_offsets, level_sizes, beams, fanout, leaf_size);
    TORCH_CHECK(mean_k.device() == dev, "meta tensors must be on the same CUDA device as qh");
    TORCH_CHECK(meta.H == H && meta.D == qh.size(2), "qh shape [H, C, D] does not match meta [H, M_all, D]");
    if (jensen_sel || jensen_log) {
        TORCH_CHECK(meta.radius != nullptr && meta.var_k != nullptr, "jensen_sel/jensen_log requires radius and var_k");
    }
    const int64_t Dv = meta.Dv;

    auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(dev);
    auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(dev);
    auto opts_u8  = torch::TensorOptions().dtype(torch::kUInt8).device(dev);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    auto out_leaf_ids   = torch::empty({H, C, b_leaf}, opts_i32);
    auto out_leaf_act   = (budget_kind != 0) ? torch::empty({H, C, b_leaf}, opts_u8) : torch::empty({0}, opts_u8);
    auto out_sum_gids   = torch::empty({H, C, T_sum}, opts_i32);
    auto out_sum_logits = torch::empty({H, C, T_sum}, opts_f32);
    auto out_sum_valid  = torch::empty({H, C, T_sum}, opts_u8);
    auto out_sum_m      = torch::empty({H, C}, opts_f32);
    auto out_sum_l      = torch::empty({H, C}, opts_f32);
    auto out_sum_o      = torch::empty({H, C, Dv}, opts_f32);
    auto out_scored     = torch::empty({H, C}, opts_i64);
    auto out_expected   = (budget_kind != 0) ? torch::empty({H, C}, opts_f32) : torch::empty({0}, opts_f32);
    auto out_sets       = keep_sets ? torch::empty({H, C, T_sets}, opts_i32) : torch::empty({0}, opts_i32);
    const void* ql_ptr    = (qlogit.has_value() && qlogit->numel() > 0) ? qlogit->data_ptr() : nullptr;
    const int32_t* kh_ptr = (k_hard.has_value() && k_hard->numel() > 0) ? k_hard->data_ptr<int32_t>() : nullptr;
    uint8_t* act_ptr      = (budget_kind != 0) ? out_leaf_act.data_ptr<uint8_t>() : nullptr;
    float* exp_ptr        = (budget_kind != 0) ? out_expected.data_ptr<float>() : nullptr;
    int32_t* sets_ptr     = keep_sets ? out_sets.data_ptr<int32_t>() : nullptr;

    GTreeKernelCounters counters{};
    auto launcher = (sm == 89) ? gtree_cuda::launch_traverse_sm89 : gtree_cuda::launch_traverse_sm80;
    launcher(
        qh.data_ptr(), q_dtype, ql_ptr, ql_dtype, meta,
        static_cast<int32_t>(C), static_cast<float>(scale),
        static_cast<int32_t>(budget_kind), static_cast<float>(mass_p), kh_ptr,
        jensen_sel ? 1 : 0, jensen_log ? 1 : 0,
        static_cast<int32_t>(max_k), static_cast<int32_t>(max_b),
        static_cast<int32_t>(T_sum), static_cast<int32_t>(T_sets),
        out_leaf_ids.data_ptr<int32_t>(), act_ptr,
        out_sum_gids.data_ptr<int32_t>(), out_sum_logits.data_ptr<float>(), out_sum_valid.data_ptr<uint8_t>(),
        out_sum_m.data_ptr<float>(), out_sum_l.data_ptr<float>(), out_sum_o.data_ptr<float>(),
        out_scored.data_ptr<int64_t>(), exp_ptr, sets_ptr,
        &counters, stream.stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto meta_stats = torch::tensor(
        {static_cast<int64_t>(sm), static_cast<int64_t>(counters.threads_or_warps_used), static_cast<int64_t>(counters.smem_bytes_per_block)},
        torch::TensorOptions().dtype(torch::kInt64)
    );
    return {
        out_leaf_ids, out_leaf_act, out_sum_gids, out_sum_logits, out_sum_valid,
        out_sum_m, out_sum_l, out_sum_o, out_scored, out_expected, out_sets, meta_stats
    };
}

std::vector<torch::Tensor> cuda_leaf_fwd_ext(
    torch::Tensor ql,
    c10::optional<torch::Tensor> keys_pages,
    c10::optional<torch::Tensor> values_pages,
    torch::Tensor keys_flat,
    torch::Tensor values_flat,
    torch::Tensor tok,
    c10::optional<torch::Tensor> page_table,
    int64_t n_full_pages,
    int64_t leaf_size,
    torch::Tensor leaf_ids,
    c10::optional<torch::Tensor> leaf_act,
    c10::optional<torch::Tensor> leaf_bias,
    torch::Tensor sum_m,
    torch::Tensor sum_l,
    torch::Tensor sum_o,
    double scale,
    int64_t force_sm
) {
    TORCH_CHECK(ql.is_cuda(), "ql must be a CUDA tensor");
    const auto dev = ql.device();
    const int32_t q_dtype = check_cuda_query_tensor(ql, "ql", dev, 3);

    const at::cuda::OptionalCUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream();
    int sm = (force_sm == 80 || force_sm == 89) ? static_cast<int>(force_sm) : detect_sm_target(ql.get_device());

    const int64_t H  = ql.size(0);
    const int64_t C  = ql.size(1);
    GTreeLeafPageDesc pages = make_page_desc(keys_pages, values_pages, keys_flat, values_flat, tok, page_table, n_full_pages, leaf_size);
    TORCH_CHECK(keys_flat.device() == dev, "page tensors must be on the same CUDA device as ql");
    TORCH_CHECK(pages.H == H && pages.D == ql.size(2), "ql [H, C, D] does not match page descriptor");

    check_cuda_tensor(leaf_ids, "leaf_ids", dev, 3, torch::kInt);
    TORCH_CHECK(leaf_ids.size(0) == H && leaf_ids.size(1) == C, "leaf_ids must match [H, C, B]");
    const int64_t B  = leaf_ids.size(2);
    const int64_t Dv = values_flat.size(2);

    if (leaf_act.has_value() && leaf_act->numel() > 0) {
        check_cuda_tensor(*leaf_act, "leaf_act", dev, 3, torch::kByte);
        TORCH_CHECK(leaf_act->sizes() == leaf_ids.sizes(), "leaf_act shape must match leaf_ids");
    }
    if (leaf_bias.has_value() && leaf_bias->numel() > 0) {
        check_cuda_tensor(*leaf_bias, "leaf_bias", dev, 3, torch::kFloat);
        TORCH_CHECK(leaf_bias->sizes() == leaf_ids.sizes(), "leaf_bias shape must match leaf_ids");
    }
    check_cuda_tensor(sum_m, "sum_m", dev, 2, torch::kFloat);
    check_cuda_tensor(sum_l, "sum_l", dev, 2, torch::kFloat);
    check_cuda_tensor(sum_o, "sum_o", dev, 3, torch::kFloat);
    TORCH_CHECK(sum_m.size(0) == H && sum_m.size(1) == C &&
                sum_l.size(0) == H && sum_l.size(1) == C &&
                sum_o.size(0) == H && sum_o.size(1) == C && sum_o.size(2) == Dv,
                "summary state shapes must match [H, C] / [H, C, Dv]");

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
    auto out     = torch::empty({H, C, Dv}, opts_f32);
    auto out_lse = torch::empty({H, C}, opts_f32);
    const uint8_t* act_ptr  = (leaf_act.has_value()  && leaf_act->numel() > 0)  ? leaf_act->data_ptr<uint8_t>() : nullptr;
    const float*   bias_ptr = (leaf_bias.has_value() && leaf_bias->numel() > 0) ? leaf_bias->data_ptr<float>()  : nullptr;

    // Optional scratch buffer for Split-Leaf parallelism when H*C is small
    const int64_t total_rows = H * C;
    int32_t split_cap = 0;
    torch::Tensor split_buf;
    float* split_m_ptr = nullptr;
    float* split_l_ptr = nullptr;
    float* split_o_ptr = nullptr;
    if (total_rows > 0 && total_rows <= 64 && pages.D <= 256 && Dv <= 256 && (B * leaf_size) >= 128) {
        const int64_t max_by_toks = (B * leaf_size + 31) / 32;
        const int64_t target_sp   = (128 + total_rows - 1) / total_rows;
        split_cap = static_cast<int32_t>(std::min<int64_t>(32, std::min<int64_t>(max_by_toks, target_sp)));
        if (split_cap >= 2) {
            const int64_t m_elems = total_rows * split_cap;
            const int64_t o_elems = m_elems * Dv;
            split_buf = torch::empty({2 * m_elems + o_elems}, opts_f32);
            split_m_ptr = split_buf.data_ptr<float>();
            split_l_ptr = split_m_ptr + m_elems;
            split_o_ptr = split_l_ptr + m_elems;
        }
    }

    GTreeKernelCounters counters{};
    auto launcher = (sm == 89) ? gtree_cuda::launch_leaf_fwd_sm89 : gtree_cuda::launch_leaf_fwd_sm80;
    launcher(
        ql.data_ptr(), q_dtype, pages,
        leaf_ids.data_ptr<int32_t>(), act_ptr, bias_ptr,
        sum_m.data_ptr<float>(), sum_l.data_ptr<float>(), sum_o.data_ptr<float>(),
        static_cast<int32_t>(C), static_cast<int32_t>(B), static_cast<float>(scale),
        out.data_ptr<float>(), out_lse.data_ptr<float>(),
        split_m_ptr, split_l_ptr, split_o_ptr, split_cap,
        &counters, stream.stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    auto stats = torch::tensor(
        {static_cast<int64_t>(sm), static_cast<int64_t>(counters.threads_or_warps_used), static_cast<int64_t>(counters.leaves_read)},
        torch::TensorOptions().dtype(torch::kInt64)
    );
    return {out, out_lse, stats};
}

std::vector<torch::Tensor> cuda_leaf_bwd_ext(
    torch::Tensor d_out,
    c10::optional<torch::Tensor> d_lse,
    torch::Tensor ql,
    torch::Tensor out,
    torch::Tensor lse,
    c10::optional<torch::Tensor> keys_pages,
    c10::optional<torch::Tensor> values_pages,
    torch::Tensor keys_flat,
    torch::Tensor values_flat,
    torch::Tensor tok,
    c10::optional<torch::Tensor> page_table,
    int64_t n_full_pages,
    int64_t leaf_size,
    torch::Tensor mean_k,
    torch::Tensor mean_v,
    torch::Tensor count,
    torch::Tensor log_cnt,
    c10::optional<torch::Tensor> radius,
    c10::optional<torch::Tensor> var_k,
    torch::Tensor level_offsets,
    torch::Tensor level_sizes,
    torch::Tensor beams,
    int64_t fanout,
    torch::Tensor leaf_ids,
    c10::optional<torch::Tensor> leaf_act,
    c10::optional<torch::Tensor> leaf_bias,
    torch::Tensor sum_gids,
    torch::Tensor sum_logits,
    torch::Tensor sum_valid,
    double scale,
    bool need_d_leaf_bias,
    bool need_d_sum_logits,
    bool jensen_logits,
    int64_t force_sm
) {
    TORCH_CHECK(ql.is_cuda(), "ql must be a CUDA tensor");
    const auto dev = ql.device();
    const int32_t q_dtype = check_cuda_query_tensor(ql, "ql", dev, 3);
    check_cuda_tensor(d_out, "d_out", dev, 3, torch::kFloat);
    check_cuda_tensor(out, "out", dev, 3, torch::kFloat);
    check_cuda_tensor(lse, "lse", dev, 2, torch::kFloat);
    if (d_lse.has_value() && d_lse->numel() > 0) {
        check_cuda_tensor(*d_lse, "d_lse", dev, 2, torch::kFloat);
        TORCH_CHECK(d_lse->sizes() == lse.sizes(), "d_lse shape must match lse");
    }

    const at::cuda::OptionalCUDAGuard guard(dev);
    auto stream = at::cuda::getCurrentCUDAStream();
    int sm = (force_sm == 80 || force_sm == 89) ? static_cast<int>(force_sm) : detect_sm_target(ql.get_device());

    const int64_t H     = ql.size(0);
    const int64_t C     = ql.size(1);
    const int64_t D     = ql.size(2);

    GTreeLeafPageDesc pages = make_page_desc(keys_pages, values_pages, keys_flat, values_flat, tok, page_table, n_full_pages, leaf_size);
    GTreeMetaDesc meta = make_meta_desc(mean_k, mean_v, count, log_cnt, radius, var_k, level_offsets, level_sizes, beams, fanout, leaf_size);
    if (jensen_logits && !need_d_sum_logits) {
        TORCH_CHECK(meta.var_k != nullptr && meta.radius != nullptr,
                    "jensen_logits backward requires non-empty var_k and radius");
    }
    TORCH_CHECK(keys_flat.device() == dev && mean_k.device() == dev, "page/meta tensors must match ql device");
    TORCH_CHECK(pages.H == H && pages.D == D && meta.H == H && meta.D == D && meta.Dv == pages.Dv,
                "page/meta dimensions mismatch ql");
    TORCH_CHECK(d_out.size(0) == H && d_out.size(1) == C && d_out.size(2) == pages.Dv &&
                out.sizes() == d_out.sizes() && lse.size(0) == H && lse.size(1) == C,
                "d_out/out/lse shapes mismatch [H, C, Dv] / [H, C]");

    check_cuda_tensor(leaf_ids, "leaf_ids", dev, 3, torch::kInt);
    TORCH_CHECK(leaf_ids.size(0) == H && leaf_ids.size(1) == C, "leaf_ids shape mismatch");
    if (leaf_act.has_value() && leaf_act->numel() > 0) {
        check_cuda_tensor(*leaf_act, "leaf_act", dev, 3, torch::kByte);
        TORCH_CHECK(leaf_act->sizes() == leaf_ids.sizes(), "leaf_act shape mismatch");
    }
    if (leaf_bias.has_value() && leaf_bias->numel() > 0) {
        check_cuda_tensor(*leaf_bias, "leaf_bias", dev, 3, torch::kFloat);
        TORCH_CHECK(leaf_bias->sizes() == leaf_ids.sizes(), "leaf_bias shape mismatch");
    }
    check_cuda_tensor(sum_gids, "sum_gids", dev, 3, torch::kInt);
    check_cuda_tensor(sum_logits, "sum_logits", dev, 3, torch::kFloat);
    check_cuda_tensor(sum_valid, "sum_valid", dev, 3, torch::kByte);
    TORCH_CHECK(sum_gids.size(0) == H && sum_gids.size(1) == C &&
                sum_logits.sizes() == sum_gids.sizes() && sum_valid.sizes() == sum_gids.sizes(),
                "summary tensors shape mismatch");

    const int64_t B     = leaf_ids.size(2);
    const int64_t T_sum = sum_gids.size(2);
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(dev);

    auto out_dq  = torch::empty({H, C, D}, opts_f32);
    auto out_dlb = need_d_leaf_bias  ? torch::empty({H, C, B}, opts_f32)     : torch::empty({0}, opts_f32);
    auto out_dsl = need_d_sum_logits ? torch::empty({H, C, T_sum}, opts_f32) : torch::empty({0}, opts_f32);

    const float*   dlse_ptr = (d_lse.has_value()    && d_lse->numel() > 0)    ? d_lse->data_ptr<float>()     : nullptr;
    const uint8_t* act_ptr  = (leaf_act.has_value() && leaf_act->numel() > 0) ? leaf_act->data_ptr<uint8_t>() : nullptr;
    const float*   bias_ptr = (leaf_bias.has_value() && leaf_bias->numel() > 0) ? leaf_bias->data_ptr<float>() : nullptr;

    GTreeKernelCounters counters{};
    auto launcher = (sm == 89) ? gtree_cuda::launch_leaf_bwd_sm89 : gtree_cuda::launch_leaf_bwd_sm80;
    launcher(
        d_out.data_ptr<float>(), dlse_ptr, ql.data_ptr(), q_dtype, out.data_ptr<float>(), lse.data_ptr<float>(),
        pages, meta,
        leaf_ids.data_ptr<int32_t>(), act_ptr, bias_ptr,
        sum_gids.data_ptr<int32_t>(), sum_logits.data_ptr<float>(), sum_valid.data_ptr<uint8_t>(),
        static_cast<int32_t>(C), static_cast<int32_t>(B), static_cast<int32_t>(T_sum), static_cast<float>(scale),
        need_d_leaf_bias ? 1 : 0, need_d_sum_logits ? 1 : 0, jensen_logits ? 1 : 0,
        out_dq.data_ptr<float>(),
        need_d_leaf_bias ? out_dlb.data_ptr<float>() : nullptr,
        need_d_sum_logits ? out_dsl.data_ptr<float>() : nullptr,
        &counters, stream.stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {out_dq, out_dlb, out_dsl};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("traverse", &cuda_traverse_ext, "gtree Block 1 CUDA traversal (sm_80 / sm_89)");
    m.def("leaf_fwd", &cuda_leaf_fwd_ext, "gtree Block 2 CUDA leaf worker forward (sm_80 / sm_89)");
    m.def("leaf_bwd", &cuda_leaf_bwd_ext, "gtree Block 2 CUDA leaf worker backward (sm_80 / sm_89)");
}
