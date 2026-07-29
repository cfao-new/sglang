#!/usr/bin/env python3
"""KT_CPP_POST helper: GIL-released C++ kernels for the INT4 prepare-weight path.

kt_postprocess_chunk(...)      - in-place per-expert transpose+repack+permute over a
                                 chunk (the committed ~3% checkpoint path).
kt_repack_temp_to_dest(...)    - per-expert repack reading a CONTIGUOUS temp[j] and
                                 writing the scattered destination gpu_t[global_ids[j]]
                                 (the bulk-copy co-design path: transpose+permute are
                                 batched in Python on the contiguous temp; only the
                                 2-D repack stays per-expert, issued fast from C++).

Same ops/order/memory as the per-expert Python baseline -> byte-identical. The
transpose+permute math is validated byte-exact on CPU; repack is the same
sgl_kernel dispatcher call.

Run with --selftest to validate transpose+permute byte-exact vs Python on CPU.
"""
import os, sys
import torch
from torch.utils.cpp_extension import load_inline

_CPP = r'''
#include <torch/extension.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <pybind11/pybind11.h>
#include <vector>

static inline at::Tensor _repack_op_call(at::Tensor w, at::Tensor perm,
                                         int64_t k, int64_t n, int64_t bits) {
  static auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("sgl_kernel::gptq_marlin_repack", "")
      .typed<at::Tensor(at::Tensor&, at::Tensor&, int64_t, int64_t, int64_t)>();
  return op.call(w, perm, k, n, bits);
}

static inline void transpose_inplace(at::Tensor T, int64_t e) {
  auto te = T.select(0, e);
  int64_t d1 = te.size(0), d2 = te.size(1);
  te.copy_(te.reshape({d2, d1}).transpose(0, 1).contiguous());
}

// in-place per-expert postprocess over a chunk (committed checkpoint path)
void kt_postprocess_chunk(
    at::Tensor w13_p, at::Tensor w2_p, at::Tensor w13_s, at::Tensor w2_s,
    at::Tensor perm, at::Tensor scale_perm, std::vector<int64_t> chunk_ids,
    int64_t w13_k, int64_t w13_n, int64_t w2_k, int64_t w2_n,
    int64_t w2_sk, int64_t group_size, int64_t num_bits, bool do_repack) {
  int64_t sp = scale_perm.size(0);
  pybind11::gil_scoped_release nogil;
  for (int64_t e : chunk_ids) {
    transpose_inplace(w13_p, e);
    transpose_inplace(w13_s, e);
    transpose_inplace(w2_p, e);
    transpose_inplace(w2_s, e);
    if (do_repack) {
      auto a = w13_p.select(0, e);
      a.copy_(_repack_op_call(a, perm, w13_k, w13_n, num_bits).reshape_as(a));
      auto b = w2_p.select(0, e);
      b.copy_(_repack_op_call(b, perm, w2_k, w2_n, num_bits).reshape_as(b));
    }
    {
      auto s = w13_s.select(0, e);
      auto s2 = s.reshape({-1, sp}).index_select(1, scale_perm).reshape({-1, w13_s.size(2)}).contiguous();
      s.copy_(s2.reshape_as(s));
    }
    {
      auto s = w2_s.select(0, e);
      auto s2 = s.reshape({-1, sp}).index_select(1, scale_perm).reshape({-1, w2_s.size(2)}).contiguous();
      s.copy_(s2.reshape_as(s));
    }
  }
}

// bulk-copy co-design: repack reads contiguous temp[j], writes gpu[global_ids[j]].
// temp tensors are already transposed (batched, in Python). No gather/scatter here:
// each repack writes one destination row (coalesced), issued fast from C++.
void kt_repack_temp_to_dest(
    at::Tensor temp_w13, at::Tensor temp_w2,
    at::Tensor gpu_w13, at::Tensor gpu_w2,
    at::Tensor perm, std::vector<int64_t> global_ids,
    int64_t w13_k, int64_t w13_n, int64_t w2_k, int64_t w2_n, int64_t num_bits) {
  int64_t C = (int64_t)global_ids.size();
  pybind11::gil_scoped_release nogil;
  for (int64_t j = 0; j < C; ++j) {
    int64_t e = global_ids[j];
    auto a_src = temp_w13.select(0, j);
    auto a_dst = gpu_w13.select(0, e);
    a_dst.copy_(_repack_op_call(a_src, perm, w13_k, w13_n, num_bits).reshape_as(a_dst));
    auto b_src = temp_w2.select(0, j);
    auto b_dst = gpu_w2.select(0, e);
    b_dst.copy_(_repack_op_call(b_src, perm, w2_k, w2_n, num_bits).reshape_as(b_dst));
  }
}

// FULL batched postprocess in one GIL-released C++ call (fixes the Stage 1a 210ms
// Python flush). temp_* are contiguous [C,...] holding the staged RAW (just copied);
// gpu_* are the [E,...] destinations. Batched transpose on the contiguous temp (no
// gather), per-expert repack temp[j]->gpu[global_ids[j]] (coalesced per-row), batched
// permute of the (transposed) scales -> scatter to gpu scales. Byte-identical to the
// per-expert path (same ops/order). The transpose covers ALL temps incl. scales
// (matches the original postprocess), then repack packed, then permute scales.
static inline void batched_transpose_inplace(at::Tensor t, int64_t C) {
  int64_t d1 = t.size(1), d2 = t.size(2);
  t.copy_(t.reshape({C, d2, d1}).transpose(1, 2).contiguous());
}
void kt_bulk_postprocess(
    at::Tensor temp_w13p, at::Tensor temp_w2p, at::Tensor temp_w13s, at::Tensor temp_w2s,
    at::Tensor gpu_w13p, at::Tensor gpu_w2p, at::Tensor gpu_w13s, at::Tensor gpu_w2s,
    at::Tensor perm, at::Tensor scale_perm, std::vector<int64_t> global_ids,
    int64_t w13_k, int64_t w13_n, int64_t w2_k, int64_t w2_n, int64_t w2_sk,
    int64_t group_size, int64_t num_bits) {
  int64_t C = (int64_t)global_ids.size();
  int64_t sp = scale_perm.size(0);
  pybind11::gil_scoped_release nogil;
  // 1. batched transpose every temp (incl. scales), in place on the contiguous temp
  batched_transpose_inplace(temp_w13p, C);
  batched_transpose_inplace(temp_w2p, C);
  batched_transpose_inplace(temp_w13s, C);
  batched_transpose_inplace(temp_w2s, C);
  // 2. per-expert repack temp -> gpu[global] (coalesced per-row dst writes)
  for (int64_t j = 0; j < C; ++j) {
    int64_t e = global_ids[j];
    auto a = temp_w13p.select(0, j);
    gpu_w13p.select(0, e).copy_(_repack_op_call(a, perm, w13_k, w13_n, num_bits).reshape_as(gpu_w13p.select(0, e)));
    auto b = temp_w2p.select(0, j);
    gpu_w2p.select(0, e).copy_(_repack_op_call(b, perm, w2_k, w2_n, num_bits).reshape_as(gpu_w2p.select(0, e)));
  }
  // 3. batched permute scales (transposed) -> scatter to gpu scales
  {
    auto g = temp_w13s.reshape({-1, sp}).index_select(1, scale_perm).reshape({C, -1, gpu_w13s.size(2)}).contiguous();
    for (int64_t j = 0; j < C; ++j) gpu_w13s.select(0, global_ids[j]).copy_(g.select(0, j));
  }
  {
    auto g = temp_w2s.reshape({-1, sp}).index_select(1, scale_perm).reshape({C, -1, gpu_w2s.size(2)}).contiguous();
    for (int64_t j = 0; j < C; ++j) gpu_w2s.select(0, global_ids[j]).copy_(g.select(0, j));
  }
}
'''

_ext = None
def get_ext():
    global _ext
    if _ext is None:
        _ext = load_inline(
            name="kt_cpp_post_v2", cpp_sources=[_CPP],
            functions=["kt_postprocess_chunk", "kt_repack_temp_to_dest", "kt_bulk_postprocess"],
            verbose=False, extra_cflags=["-O3"])
    return _ext


def _selftest():
    from sglang.srt.layers.quantization.marlin_utils import marlin_permute_scales, get_scale_perms
    torch.manual_seed(0)
    E, group_size, w13_n, w2_sk = 24, 32, 4096, 2048
    ids = sorted(set([0, 1, 3, 5, 6, 10, 11, 23]))
    base = {
        "w13_s": (torch.randn(E, 224, 4096) * 0.05).to(torch.bfloat16),
        "w2_s":  (torch.randn(E, 64, 7168) * 0.05).to(torch.bfloat16),
    }
    scale_perm, _ = get_scale_perms()
    scale_perm = torch.as_tensor(scale_perm, dtype=torch.long)

    def ref(t):
        w13_s, w2_s = t["w13_s"], t["w2_s"]
        for e in ids:
            for st in (w13_s, w2_s):
                d1, d2 = st.size(1), st.size(2)
                st[e] = st[e].reshape(d2, d1).T.contiguous()
            w13_s[e] = marlin_permute_scales(w13_s[e], w13_n, w13_s.shape[2], group_size).view(w13_s[e].shape)
            w2_s[e]  = marlin_permute_scales(w2_s[e],  w2_sk, w2_s.shape[2],  group_size).view(w2_s[e].shape)
        return t

    dummy_p = torch.zeros(E, 4, 4, dtype=torch.int32)
    ext = get_ext()
    a = ref({k: v.clone() for k, v in base.items()})
    cw13s, cw2s = base["w13_s"].clone(), base["w2_s"].clone()
    ext.kt_postprocess_chunk(dummy_p.clone(), dummy_p.clone(), cw13s, cw2s,
                             torch.empty(0, dtype=torch.int32), scale_perm, ids,
                             7168, 4096, 2048, 7168, 2048, group_size, 4, False)
    ok13 = torch.equal(a["w13_s"], cw13s)
    ok2 = torch.equal(a["w2_s"], cw2s)
    print(f"kt_postprocess_chunk transpose+permute vs python:  w13_s={'EXACT' if ok13 else 'X'}  w2_s={'EXACT' if ok2 else 'X'}")
    print("SELFTEST:", "PASS" if (ok13 and ok2) else "FAIL")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()
