// C ABI over the vendored Strata prompt kernels the native qwen4_exp
// prefill drives (#428): the routed experts of a chunk on Strata's fused
// int8 kernels, grouped on the device, plus the batched router and the
// MoE combine.
//
// The same error contract as engine_shim.cu: every entry point catches
// and returns a status, 0 on success, otherwise a CUDA error code or -1
// for a thrown error, whose message `neuron_prefill_last_error` returns.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

namespace fused = strata::prefill::fused;
namespace pf = strata::prefill;

namespace {

thread_local std::string g_last_error;

template <typename F>
int guarded(F&& f) {
    try {
        f();
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return -1;
    } catch (...) {
        g_last_error = "unknown exception";
        return -1;
    }
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) {
        g_last_error = cudaGetErrorString(status);
        return (int) status;
    }
    return 0;
}

// GGUF Q8_0 blocks (an f16 scale, then 32 int8 values) to FP16, one
// thread per value: the prompt path dequantizes a dense weight once per
// chunk and multiplies it on the FP16 tensor cores, as upstream's
// `Gemm::native` does.
__global__ void dequant_q8_0_f16_kernel(const uint8_t* __restrict__ blocks, __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* b = blocks + (i / 32) * 34;
    const __half d = *reinterpret_cast<const __half*>(b);
    const int8_t q = static_cast<int8_t>(b[2 + i % 32]);
    out[i] = __float2half(__half2float(d) * (float) q);
}

}  // namespace

extern "C" {

const char* neuron_prefill_last_error() { return g_last_error.c_str(); }

/// Turns on the fused prompt experts for every expert pair of the
/// UD-IQ4_XS pack: IQ4_XS gate/up with IQ4_NL, Q5_0 and Q8_0 downs.
/// Upstream reads these switches once, at its first launch, so this
/// must run before any. An operator's own setting wins (no overwrite).
void neuron_prefill_configure() {
    setenv("STRATA_PF_FUSED", "1", 0);
    setenv("STRATA_PF_FUSED_Q50", "1", 0);
    setenv("STRATA_PF_FUSED_Q8D", "1", 0);
}

/// Whether the fused kernels cover this gate/up and down pair on the
/// current device.
int neuron_prefill_experts_supported(int gu_type, int d_type) {
    return fused::native_supported(gu_type, d_type) ? 1 : 0;
}

/// Bytes of `rows` activation rows of `cols` values in the kernels' int8 form.
size_t neuron_prefill_act_bytes(int64_t rows, int64_t cols) { return fused::act_bytes(rows, cols); }

/// Bytes of the grouping tables for `n` routed rows over `n_expert` experts.
size_t neuron_prefill_group_bytes(int64_t n, int n_expert) { return fused::group_bytes(n, n_expert); }

/// Experts per launch of `neuron_prefill_experts`.
int neuron_prefill_max_batch() { return fused::kMaxBatch; }

int neuron_prefill_quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    return guarded([&] { fused::quantize_act_native(x, rows, cols, xa, stream); });
}

/// Router logits `(T, n_expert)` to the top-k ids and weights of each row.
int neuron_prefill_route(const float* logits, int32_t* ids, float* weights, int64_t t, int64_t n_expert,
                         void* stream) {
    return guarded([&] { pf::route(logits, ids, weights, t, n_expert, stream); });
}

/// Groups the `n = T * k` routed pairs by expert on the device: per
/// expert its rows and tiles in `scratch`, `slot[i]` the output row of
/// pair i and `src[row]` its token.
int neuron_prefill_group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot,
                         int32_t* src, void* stream) {
    return guarded([&] { fused::group(ids, n, k, n_expert, scratch, slot, src, stream); });
}

/// Experts [e0, e1) of one layer, `e1 - e0 <= neuron_prefill_max_batch()`:
/// `blobs[e - e0]` is expert e's native blob on the device (gate rows,
/// then up at `up_off`, then down at `down_off`), read only when the
/// expert has rows. Gate/up from `xa` through `src`, SwiGLU, H into
/// `ha`, down into `dm` at the rows of the grouping.
int neuron_prefill_experts(const uint8_t* const* blobs, int e0, int e1, int gu_type, int d_type, size_t gu_row,
                           size_t d_row, size_t up_off, size_t down_off, int n_expert, int64_t n,
                           const void* scratch, const void* xa, const int32_t* src, void* ha, float* dm,
                           void* stream) {
    return guarded([&] {
        if (e1 - e0 > fused::kMaxBatch || e1 < e0) throw std::runtime_error("expert batch out of range");
        fused::Batch b;
        b.e0 = e0;
        b.e1 = e1;
        for (int e = e0; e < e1; ++e) b.blob[e - e0] = blobs[e - e0];
        const fused::NativeGeom g{gu_type, d_type, gu_row, d_row, up_off, down_off};
        fused::want_dm_f16(false);
        fused::experts_native(b, g, n_expert, n, scratch, xa, src, ha, dm, stream);
    });
}

/// `bo[t] = sum_k w[t, k] * dm[slot[t, k]] + sigmoid(sg[t]) * shared[t]`,
/// as the prompt path combines a layer's experts.
int neuron_prefill_moe_combine(const float* dm, const int32_t* slot, const float* w, const float* shared,
                               const float* sg, float* bo, int64_t t, void* stream) {
    return guarded([&] { pf::moe_combine(dm, slot, w, shared, sg, bo, t, stream, nullptr); });
}

/// `n` values (a multiple of 32) of Q8_0 blocks to FP16.
int neuron_prefill_dequant_q8_0_f16(const void* blocks, int64_t n, uint16_t* out, void* stream) {
    return guarded([&] {
        if (n % 32 != 0) throw std::runtime_error("Q8_0 tensors hold whole 32-value blocks");
        const int64_t grid = (n + 255) / 256;
        dequant_q8_0_f16_kernel<<<(unsigned) grid, 256, 0, (cudaStream_t) stream>>>(
            static_cast<const uint8_t*>(blocks), reinterpret_cast<__half*>(out), n);
    });
}

/// `n` floats to FP16 (saturated).
int neuron_prefill_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    return guarded([&] { pf::to_f16(x, y, n, stream); });
}

/// `n` floats to BF16 (round to nearest even).
int neuron_prefill_to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    return guarded([&] { pf::to_bf16(x, y, n, stream, nullptr); });
}

/// `rows` rows of the shared expert's hidden: SiLU(gate) * up, as FP16.
int neuron_prefill_swiglu_pair(const float* gate, const float* up, uint16_t* h16, int64_t rows, void* stream) {
    return guarded([&] { pf::swiglu_pair(gate, up, h16, rows, stream); });
}

// ---- the hyper-connection read and write of a chunk, and the GDN mixer
// over it (N2 of #428). The decode engine's state layouts: the conv
// history [channel][3], oldest first, and the recurrent state
// (S, h_v, S), j fastest.

int neuron_prefill_gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T,
                              void* stream) {
    return guarded([&] { pf::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream); });
}

int neuron_prefill_gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream) {
    return guarded([&] { pf::gr_silu(lo, lo16, T, stream); });
}

int neuron_prefill_gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed,
                            uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    return guarded([&] { pf::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h); });
}

int neuron_prefill_gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    return guarded([&] { pf::gr_write(R, bo, inj, inj_ld, T, stream); });
}

int neuron_prefill_gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T,
                             void* stream) {
    return guarded([&] { pf::gdn_gates(ab, dt, ssm_a, gate, beta, T, stream); });
}

int neuron_prefill_gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps,
                            void* stream) {
    return guarded([&] { pf::gdn_conv(history, qkv, conv_w, h, T, eps, stream); });
}

int neuron_prefill_gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                                  const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream) {
    return guarded([&] { pf::gdn_recurrence(state, h, gate, beta, z, gamma, eps, y, y16, T, stream); });
}

}  // extern "C"

