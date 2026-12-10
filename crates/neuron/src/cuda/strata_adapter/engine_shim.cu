// C ABI over the vendored Strata decode kernels the native qwen4_exp
// engine drives (#427): linear attention, the hyper-connection, the
// router, the MoE combine and the BF16 projections.
//
// Several of these throw on invalid geometry. An exception must not
// unwind into Rust, so every entry point catches and returns a status:
// 0 on success, otherwise a CUDA error code or -1 for a thrown error,
// whose message `neuron_engine_last_error` returns.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gr.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_gdn.hpp"
#include "strata/kernels/native_moe.hpp"
#include "strata/kernels/native_ple_postops.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/pdl.hpp"

namespace k = strata::kernels;

// Programmatic dependent launch is defined upstream in verify_kernels.cu,
// with the verify-window machinery the engine does not use. With
// `pdl_scope()` off, `launch_pdl` takes its ordinary launch, which is all
// the decode kernels need; PDL comes in with the verify windows (#313).
namespace strata::kernels {
bool& pdl_scope() {
    static thread_local bool on = false;
    return on;
}
bool pdl_supported() { return false; }
bool pdl_launch_ok(const void*, cudaStream_t) { return false; }
// fused_gr.cu's profiling stamps, defined upstream with the verify windows;
// only called with a stamp buffer, which the engine never passes.
void gpu_stamp(unsigned long long*, int, void*) {}
}  // namespace strata::kernels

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

// The shared expert's elementwise steps, which upstream fuses into code
// the engine does not vendor: SiLU(gate) * up, and scaling the expert's
// output by the sigmoid of its one-scalar gate.
// After an append that completed a block (step[kStepPos] % 4 == 3), rotates
// that block's pooled key by `delta` more positions: rope(x, c + delta) =
// rope(rope(x, c), delta), so a block the indexer rotated at its first cell's
// index c ends at c + delta, the text-axis place an image left it (#314).
// Strata's pairing: dims (i, i + n_rot/2), angle = pos * freq_base^(-2i/n_rot).
__global__ void qsa_block_shift_kernel(float* pooled, const int32_t* step, int32_t delta, int dim, int n_rot,
                                       float freq_base) {
    const int pos = step[0];
    if (pos % 4 != 3) return;
    float* row = pooled + (size_t) (pos / 4) * dim;
    const int half = n_rot / 2;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const double angle = (double) delta * pow((double) freq_base, -2.0 * i / n_rot);
        const float c = (float) cos(angle), s = (float) sin(angle);
        const float a = row[i], z = row[i + half];
        row[i] = a * c - z * s;
        row[i + half] = a * s + z * c;
    }
}

__global__ void swiglu_kernel(const float* gate, const float* up, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

// The MoE combine with the shared expert's gate folded in: `shared` is the
// shared expert's unscaled output and `gate[0]` its raw gate logit. The
// same bits as `scale_by_sigmoid_kernel` on `shared` followed by
// `native_moe_combine`'s float4 kernel: the gate's sigmoid as that kernel
// computes it, the scaled row rounded on its own, the routed parts as the
// first product rounded then one FMA per expert in order, then the add.
__global__ void combine_gated_kernel(const float4* parts, const float* weights, const float4* shared,
                                     const float* gate, float4* out, int64_t n4, int k) {
    const int64_t c = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (c >= n4) return;
    const float g = 1.0f / (1.0f + expf(-gate[0]));
    const float w0 = weights[0];
    const float4 p0 = parts[c];
    float4 sum = make_float4(__fmul_rn(p0.x, w0), __fmul_rn(p0.y, w0), __fmul_rn(p0.z, w0), __fmul_rn(p0.w, w0));
    for (int e = 1; e < k; ++e) {
        const float w = weights[e];
        const float4 p = parts[int64_t(e) * n4 + c];
        sum.x = fmaf(p.x, w, sum.x);
        sum.y = fmaf(p.y, w, sum.y);
        sum.z = fmaf(p.z, w, sum.z);
        sum.w = fmaf(p.w, w, sum.w);
    }
    const float4 sh = shared[c];
    out[c] = make_float4(__fadd_rn(sum.x, __fmul_rn(sh.x, g)), __fadd_rn(sum.y, __fmul_rn(sh.y, g)),
                         __fadd_rn(sum.z, __fmul_rn(sh.z, g)), __fadd_rn(sum.w, __fmul_rn(sh.w, g)));
}

__global__ void scale_by_sigmoid_kernel(float* x, const float* gate, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= 1.0f / (1.0f + expf(-gate[0]));
}

// ---- dense decode attention over a cache allocated once (#427).
//
// The cache is `[position][kv_head][head_dim]` f32. The current position
// lives in device memory (`pos[0]`), so nothing here takes a per-token
// argument and the step can be captured.

// Writes one token's rows (`width` floats each, `src_b` optional) into
// `dst_a[pos * width]` and `dst_b[pos * width]`.
__global__ void append_rows_kernel(const float* src_a, const float* src_b, float* dst_a, float* dst_b,
                                   const int* pos, int width) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    const size_t at = (size_t) pos[0] * width + i;
    dst_a[at] = src_a[i];
    if (src_b != nullptr) dst_b[at] = src_b[i];
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One block of 8 warps per query head, D = 256 (8 values per lane). Each
// warp takes positions w, w + 8, ... up to pos[0], keeping an online
// softmax; the warps' partial results are merged at the end. The output
// is multiplied by sigmoid(gate) (Qwen's per-head output gate), the gate
// row of head h at `gate[h * gate_stride]`.
template <int D>
__global__ void __launch_bounds__(256) decode_attn_kernel(const float* q, const float* kc, const float* vc,
                                                          const int* pos, int kv_heads, int group, float scale,
                                                          const float* gate, int gate_stride, float* out) {
    constexpr int PER = D / 32;
    constexpr int WARPS = 8;
    const int h = blockIdx.x, kvh = h / group;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int n = pos[0] + 1;
    float qv[PER], acc[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) {
        qv[i] = q[(size_t) h * D + lane * PER + i];
        acc[i] = 0.0f;
    }
    float m = -INFINITY, l = 0.0f;
    for (int p = warp; p < n; p += WARPS) {
        const float* kr = kc + ((size_t) p * kv_heads + kvh) * D + lane * PER;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < PER; ++i) dot += qv[i] * kr[i];
        const float sc = warp_sum(dot) * scale;
        const float m_new = fmaxf(m, sc);
        const float corr = expf(m - m_new), e = expf(sc - m_new);
        l = l * corr + e;
        const float* vr = vc + ((size_t) p * kv_heads + kvh) * D + lane * PER;
#pragma unroll
        for (int i = 0; i < PER; ++i) acc[i] = acc[i] * corr + e * vr[i];
        m = m_new;
    }
    __shared__ float s_m[WARPS], s_l[WARPS];
    __shared__ float s_acc[WARPS][D];
    if (lane == 0) {
        s_m[warp] = m;
        s_l[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < PER; ++i) s_acc[warp][lane * PER + i] = acc[i];
    __syncthreads();
    float mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) mx = fmaxf(mx, s_m[w]);
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < WARPS; ++w) total += s_m[w] == -INFINITY ? 0.0f : s_l[w] * expf(s_m[w] - mx);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w)
            if (s_m[w] != -INFINITY) v += s_acc[w][d] * expf(s_m[w] - mx);
        const float g = gate[(size_t) h * gate_stride + d];
        out[(size_t) h * D + d] = v / total * (1.0f / (1.0f + expf(-g)));
    }
}

// A greedy decode step's token, drawn where the logits are. `ops` is the
// host's penalty program (`PenaltyOp` in sampler.rs), read in place from
// pinned host memory: each listed logit gets the repetition penalty when
// `repeat` is set (a non-negative value divided, a negative one
// multiplied), then `sub` subtracted, with the host's IEEE arithmetic
// (no fused multiply-add). The penalised logits are then reduced to
// candle's argmax: the first index of the maximum, a NaN never winning,
// and index 0 when the first value is NaN. One block: the program's
// writes are visible to the scan after the barrier.
struct PenaltyOp {
    uint32_t index;
    uint32_t repeat;
    float sub;
};

constexpr int kPickThreads = 1024;

__device__ __forceinline__ bool pick_better(float x, int i, float best, int at) {
    return x > best || (x == best && i < at);
}

__global__ void __launch_bounds__(kPickThreads)
greedy_pick_kernel(float* logits, int vocab, const PenaltyOp* ops, int n_ops, float repeat, int* out) {
    for (int j = threadIdx.x; j < n_ops; j += kPickThreads) {
        const PenaltyOp op = ops[j];
        if (op.index >= static_cast<uint32_t>(vocab)) continue;
        float x = logits[op.index];
        if (op.repeat) x = x >= 0.0f ? __fdiv_rn(x, repeat) : __fmul_rn(x, repeat);
        logits[op.index] = __fsub_rn(x, op.sub);
    }
    __syncthreads();
    // -inf with no index: any value, -inf included, takes its place.
    float best = -__int_as_float(0x7f800000);
    int at = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += kPickThreads) {
        const float x = logits[i];
        if (pick_better(x, i, best, at)) {
            best = x;
            at = i;
        }
    }
    for (int d = 16; d > 0; d >>= 1) {
        const float x = __shfl_down_sync(0xffffffffu, best, d);
        const int i = __shfl_down_sync(0xffffffffu, at, d);
        if (pick_better(x, i, best, at)) {
            best = x;
            at = i;
        }
    }
    __shared__ float bests[kPickThreads / 32];
    __shared__ int ats[kPickThreads / 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        bests[warp] = best;
        ats[warp] = at;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int w = 1; w < kPickThreads / 32; ++w) {
            if (pick_better(bests[w], ats[w], best, at)) {
                best = bests[w];
                at = ats[w];
            }
        }
        // candle's scan starts from the first value and only moves on a
        // strictly greater one, so a NaN there is never left.
        *out = (vocab == 0 || logits[0] != logits[0]) ? 0 : at;
    }
}

// `dst` = `times` copies of the `n`-float row `src` (the embedding into
// every residual stream).
__global__ void repeat_row_kernel(const float* src, float* dst, int n, int times) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * times) dst[i] = src[i % n];
}

__global__ void add_inplace_kernel(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// PLE's conv history, row-fastest (`hist[row + 9 * channel]`): drop the
// oldest row and append this token's normalized value. One thread owns a
// channel, so the in-place shift is well defined.
__global__ void ple_history_kernel(float* hist, const float* normalized, int channels) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* row = hist + (size_t) c * 9;
#pragma unroll
    for (int r = 0; r < 8; ++r) row[r] = row[r + 1];
    row[8] = normalized[c];
}

// x[h * dim + d] *= sigmoid(gate[h * gate_stride + d]): the attention
// output gated by the second half of each head's [query | gate] row.
__global__ void gate_strided_kernel(float* x, const float* gate, int heads, int dim, int gate_stride) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * dim) return;
    const int h = i / dim, d = i - h * dim;
    const float g = gate[(size_t) h * gate_stride + d];
    x[i] *= 1.0f / (1.0f + expf(-g));
}

k::GrShapes gr_shapes(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    k::GrShapes s;
    s.n_embd = n_embd;
    s.hc = hc;
    s.hc_lr = hc_lr;
    return s;
}


// The LM head in its GGUF form, Q6_K, against the q8_1-quantized mixer
// output: Strata's `native_q6_k_mmvq` for one column (one row per block of
// four warps, a warp per Q6_K block in turn), with llama.cpp's Q6_K x q8_1
// integer chain as `iq_kernels.cu` vendors it. Half the bytes of a BF16
// head, which matters both to the card's memory and to every decode step.
struct HeadQ6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    __half d;
};
struct HeadQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(HeadQ6KBlock) == 210, "Q6_K block");
static_assert(sizeof(HeadQ81Block) == 36, "q8_1 block");

__device__ __forceinline__ int head_load_b2(const void* p, int i32) {
    const uint16_t* x = static_cast<const uint16_t*>(p);
    return x[2 * i32] | (x[2 * i32 + 1] << 16);
}

// One lane's share (iqs in [0, 32)) of a Q6_K block against the eight
// q8_1 blocks of the same 256 values.
__device__ __forceinline__ float head_q6k_dot(const HeadQ6KBlock* __restrict__ w,
                                              const HeadQ81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = head_load_b2(w->ql, iqs);
    const int vh = head_load_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int sc = w->scales[scale_offset + 4 * i];
        const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = __vsubss4(vil | vih, 0x20202020);
        const HeadQ81Block& q = x[bq8_offset + 2 * i];
        const int u = reinterpret_cast<const int*>(q.qs)[iqs % 8];
        sumf += __low2float(q.ds) * (__dp4a(vi, u, 0) * sc);
    }
    return __half2float(w->d) * sumf;
}

__global__ void __launch_bounds__(128, 1) head_q6k_kernel(const HeadQ6KBlock* __restrict__ w,
                                                          const HeadQ81Block* __restrict__ x,
                                                          float* __restrict__ y, int n_in) {
    const int tid = 32 * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const HeadQ6KBlock* wr = w + size_t(blockIdx.x) * nb;
    float sum = 0.0f;
    for (int kbx = tid / 32; kbx < nb; kbx += 4) sum += head_q6k_dot(wr + kbx, x + 8 * kbx, tid % 32);
    __shared__ float partial[3][32];
    if (threadIdx.y > 0) partial[threadIdx.y - 1][threadIdx.x] = sum;
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int l = 0; l < 3; ++l) sum += partial[l][threadIdx.x];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (threadIdx.x == 0) y[blockIdx.x] = sum;
}

}  // namespace

// A QSA layer's K/V cache, in one of two forms: FP16 values (`k16`, `v16`)
// or int8 codes with an FP16 scale per 64 values (`kq`, `vq`, `ks`, `vs`).
// The pointers of the form not in use are null.
struct NeuronKv {
    uint16_t* k16;
    uint16_t* v16;
    int8_t* kq;
    int8_t* vq;
    uint16_t* ks;
    uint16_t* vs;
};

static strata::kernels::QsaAttnPools pools_of(const NeuronKv* kv, const int32_t* page_table) {
    strata::kernels::QsaAttnPools p;
    p.k_pool = kv->k16;
    p.v_pool = kv->v16;
    p.k_q = kv->kq;
    p.v_q = kv->vq;
    p.k_scale = kv->ks;
    p.v_scale = kv->vs;
    p.page_table = page_table;
    return p;
}

extern "C" {

const char* neuron_engine_last_error() { return g_last_error.c_str(); }

/// Selects the pinned single-token FP32 contract for the hyper-connection
/// and GDN kernels, as Strata's decode does. Call before any capture.
void neuron_engine_configure() {
    k::gr_set_native_mmvf(true);
    k::native_gdn_set_enabled(true);
    k::native_router_set_enabled(true);
    k::native_moe_combine_set_enabled(true);
}

// Either read's workspace: `gr_read`'s, or the Q8_0 read's `lo`, `rs` and
// its `hc * n_embd` float scratch, each 256-byte aligned.
size_t neuron_gr_workspace_bytes(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    const auto up = [](size_t b) { return (b + 255) / 256 * 256; };
    const size_t q8 = up(hc_lr * 4) + up(hc * 4) + up(hc * n_embd * 4);
    const size_t bf16 = k::gr_workspace_bytes(gr_shapes(n_embd, hc, hc_lr));
    return bf16 > q8 ? bf16 : q8;
}

// `neuron_gr_read` with the down and up projections in the GGUF's Q8_0
// (Strata's STRATA_HC_Q8 read, `fused_gr_read_multi` for one token). The
// injection rows are Q8_0 too where `q8_inject` is not null, as upstream's
// decode reads them; BF16 `w_inject` otherwise. With `q8_mixed` and
// `q8_cnt` (n_embd / 32 counters, zeroed once: the kernels reset them)
// the read may also write `mixed` as q8_1 blocks (upstream's
// STRATA_QFUSE), quantized as upstream's fast-math quantizer does: a code
// at a near-tie can be one off neuron_strata_quantize_q8_1's IEEE one.
// `*q8_written` says whether it did. With `bo_prev` (and `inj_prev` and
// `r_out`) the read first applies the previous half's write, as
// `neuron_gr_write(residual, bo_prev, inj_prev) -> r_out` would (upstream's
// `apply`): it reads `residual` plus the gated output and leaves that sum in
// `r_out`.
int neuron_gr_read_q8(const float* residual, const float* w_norm, const void* q8_down, const void* q8_up,
                      const uint16_t* w_inject, const void* q8_inject, float eps, int64_t n_embd, int64_t hc,
                      int64_t hc_lr, void* workspace, float* mixed, float* inject, void* q8_mixed,
                      unsigned* q8_cnt, int* q8_written, const float* bo_prev, const float* inj_prev, float* r_out,
                      void* stream) {
    return guarded([&] {
        if (!k::fused_gr_supported(n_embd, hc, hc_lr)) throw std::invalid_argument("gr_read_q8: unsupported shape");
        const auto up = [](size_t b) { return (b + 255) / 256 * 256; };
        char* ws = static_cast<char*>(workspace);
        k::FusedGrArgs a;
        a.R = residual;
        a.w_norm = w_norm;
        a.q8_down = static_cast<const uint8_t*>(q8_down);
        a.q8_up = static_cast<const uint8_t*>(q8_up);
        a.w_inject = w_inject;
        a.q8_inject = static_cast<const uint8_t*>(q8_inject);
        a.eps = eps;
        a.lo = reinterpret_cast<float*>(ws);
        a.rs = reinterpret_cast<float*>(ws + up(hc_lr * 4));
        a.inject_out = inject;
        a.mixed = mixed;
        a.q8_mixed = static_cast<uint8_t*>(q8_mixed);
        a.q8_cnt = q8_cnt;
        a.apply = bo_prev != nullptr;
        a.bo_prev = bo_prev;
        a.inj_prev = inj_prev;
        a.R_out = r_out;
        float* xn = reinterpret_cast<float*>(ws + up(hc_lr * 4) + up(hc * 4));
        const bool wrote = k::fused_gr_read_multi(&a, 1, xn, stream);
        if (q8_written) *q8_written = wrote && q8_mixed != nullptr ? 1 : 0;
    });
}

// `n_blocks` Q8_0 blocks to BF16, for the prompt path's GEMMs.
int neuron_hc_dequant_q8_0(const void* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
    return guarded([&] { k::fused_gr_dequant_q8_0(static_cast<const uint8_t*>(q8), bf16, n_blocks, stream); });
}

int neuron_gr_read(const float* residual, const float* w_norm, const uint16_t* w_down, const uint16_t* w_up,
                   const uint16_t* w_inject, float eps, int64_t n_embd, int64_t hc, int64_t hc_lr, void* workspace,
                   float* mixed, float* inject, void* stream) {
    return guarded([&] {
        const k::GrShapes s = gr_shapes(n_embd, hc, hc_lr);
        k::GrWorkspace ws;
        k::gr_workspace_init(s, workspace, ws);
        k::gr_read(residual, w_norm, w_down, w_up, w_inject, eps, s, ws, mixed, inject, stream);
    });
}

int neuron_gr_write(const float* residual, const float* block_out, const float* inject, int64_t n_embd, int64_t hc,
                    int64_t hc_lr, float* residual_out, void* stream) {
    return guarded([&] {
        k::gr_write(residual, block_out, inject, gr_shapes(n_embd, hc, hc_lr), residual_out, stream);
    });
}

int neuron_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    return guarded([&] { k::fused_gdn_conv_l2(history, qkv, conv_w, h, channels, qk_heads, eps, stream); });
}

int neuron_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt,
                  const float* ssm_a, float* gate, float* beta, int n_embd, int h_v, void* stream) {
    return guarded([&] { k::fused_gdn_ab(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, stream); });
}

int neuron_gdn_step_norm(float* state, const float* q, const float* k_, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    return guarded(
        [&] { k::fused_gdn_step_norm(state, q, k_, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream); });
}

int neuron_bf16_gemv(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out, void* stream) {
    return guarded([&] { k::bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream); });
}

// `y = W x` for a Q6_K `w` of `n_out` rows: `x` (`n_in` f32) is quantized
// to q8_1 into `xq` (`n_in / 32` blocks of 36 bytes) first.
int neuron_head_q6k(const float* x, const void* w, void* xq, float* y, int64_t n_in, int64_t n_out,
                    void* stream) {
    return guarded([&] {
        if (n_in % 256 != 0 || n_out <= 0 || n_out > INT32_MAX) throw std::invalid_argument("head_q6k: bad shape");
        k::quantize_q8_1_rows(x, 1, n_in, xq, stream);
        head_q6k_kernel<<<unsigned(n_out), dim3(32, 4), 0, (cudaStream_t) stream>>>(
            static_cast<const HeadQ6KBlock*>(w), static_cast<const HeadQ81Block*>(xq), y, int(n_in));
    });
}

/// One token's top-`k` of `n_expert` router logits. Flash-Next's 512/10
/// and Qwen4-35B-A3B's 256/8 are the pairs with kernels.
int neuron_router_topk(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream) {
    if (!k::native_router_topk_supported(n_expert, k)) return 2;
    return guarded([&] { k::native_router_topk(logits, ids, weights, n_expert, k, 1, stream); });
}

int neuron_moe_combine(const float* parts, const float* weights, const float* shared, float* output, int64_t n_embd,
                       int64_t k_, void* stream) {
    return guarded([&] { k::native_moe_combine(parts, weights, shared, output, n_embd, k_, stream); });
}

int neuron_append_rows(const float* src_a, const float* src_b, float* dst_a, float* dst_b, const int* pos, int width,
                       void* stream) {
    return guarded([&] {
        append_rows_kernel<<<(width + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(src_a, src_b, dst_a,
                                                                                              dst_b, pos, width);
    });
}

int neuron_decode_attn(const float* q, const float* kc, const float* vc, const int* pos, int heads, int kv_heads,
                       int head_dim, float scale, const float* gate, int gate_stride, float* out, void* stream) {
    return guarded([&] {
        if (head_dim != 256 || heads % kv_heads != 0) throw std::invalid_argument("decode attention: head_dim 256 only");
        decode_attn_kernel<256><<<heads, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            q, kc, vc, pos, kv_heads, heads / kv_heads, scale, gate, gate_stride, out);
    });
}

int neuron_norm_rope(const float* x, int in_stride, const float* gamma, float* out, int rows, int head_dim, int n_rot,
                     float eps, const int* positions, void* stream) {
    return guarded([&] {
        const k::RopeScaling scaling{};
        k::native_qsa_rms_norm_rope(x, in_stride, gamma, out, rows, head_dim, n_rot, eps, scaling, positions, stream);
    });
}

int neuron_embed_rows(int ggml_type, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok,
                      int64_t n_embd, float* out, void* stream) {
    return guarded([&] { k::iq_embed_rows(ggml_type, table, row_bytes, tokens, n_tok, n_embd, out, stream); });
}

int neuron_greedy_pick(float* logits, int vocab, const void* ops, int n_ops, float repeat, int* out,
                       void* stream) {
    return guarded([&] {
        greedy_pick_kernel<<<1, kPickThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            logits, vocab, static_cast<const PenaltyOp*>(ops), n_ops, repeat, out);
    });
}

int neuron_repeat_row(const float* src, float* dst, int n, int times, void* stream) {
    return guarded([&] {
        repeat_row_kernel<<<(n * times + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(src, dst, n, times);
    });
}

int neuron_ple_postops(const float* projected_key, const float* hidden, const float* value,
                       const float* history, const float* norm_key, const float* norm_query,
                       const float* norm_conv, const uint16_t* conv1d_f16, float* key, float* normalized,
                       float* gate, float* gated, float* conv, float* result, void* stream) {
    return guarded([&] {
        k::PleWeights w;
        w.norm_key = norm_key;
        w.norm_query = norm_query;
        w.norm_conv = norm_conv;
        w.conv1d_f16 = conv1d_f16;
        // The query's scratch is reused for the normalized gated values,
        // the one alias the kernel allows besides result == hidden.
        k::NativePlePostopsBuffers b{key, normalized, gate, gated, normalized, conv, result};
        k::native_ple_postops(projected_key, hidden, value, history, w, b, stream);
    });
}

// The prompt path's PLE post-ops over `t` tokens at once (#428), the
// arithmetic of `t` calls of the above with the history advanced after
// each: `key` (t x hc*n, normalized in place), `hidden` (t x hc*n, the
// result), `value` (t x n); `query_norm`, `gated` (t x hc*n) and `gate`
// (t x hc) are scratch.
int neuron_ple_postops_batch(float* key, float* hidden, const float* value, float* history,
                             const float* norm_key, const float* norm_query, const float* norm_conv,
                             const uint16_t* conv1d_f16, float* query_norm, float* gated, float* gate, int t,
                             void* stream) {
    return guarded([&] {
        k::PleWeights w;
        w.norm_key = norm_key;
        w.norm_query = norm_query;
        w.norm_conv = norm_conv;
        w.conv1d_f16 = conv1d_f16;
        k::native_ple_postops_batch(key, hidden, value, history, w, query_norm, gated, gate, t, stream);
    });
}

int neuron_ple_history_advance(float* hist, const float* normalized, int channels, void* stream) {
    return guarded([&] {
        ple_history_kernel<<<(channels + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
            hist, normalized, channels);
    });
}

// ---- QSA (sparse attention), at Strata's geometry for this model:
// 4-cell pages, a 2,048-cell budget, the indexer's 4 x 128 query.

int64_t neuron_qsa_cap() { return k::qsa_selection_width(k::kTopkMaxCells, k::qsa_real_shapes()); }

uint64_t neuron_qsa_attn_scratch_floats(int64_t cap) {
    return k::qsa_decode_attn_scratch_floats(cap, k::qsa_real_shapes());
}

int neuron_qsa_kv_append(const NeuronKv* kv, const int32_t* page_table, const int32_t* step, const float* k,
                         const float* v, void* stream) {
    return guarded([&] {
        if (kv->kq)
            k::kv_append_q8_step(kv->kq, kv->vq, kv->ks, kv->vs, page_table, step, k, v, k::qsa_real_shapes(), stream);
        else
            k::kv_append_step(kv->k16, kv->v16, page_table, step, k, v, k::qsa_real_shapes(), stream);
    });
}

int neuron_qsa_indexer_append(const float* raw, const int32_t* step, int32_t pos_base, const float* gamma, float eps,
                              float* tail, float* dead, float* pooled, int32_t* block_pos, int64_t max_cells,
                              void* stream) {
    return guarded([&] {
        const k::QsaIndexerBuffers b{tail, dead, pooled, block_pos};
        k::native_qsa_indexer_append(raw, step + k::kStepPos, pos_base, gamma, eps, b, k::qsa_real_shapes(),
                                     max_cells, k::RopeScaling{}, stream);
    });
}

int neuron_qsa_block_shift(float* pooled, const int32_t* step, int32_t delta, void* stream) {
    const k::QsaShapes s = k::qsa_real_shapes();
    qsa_block_shift_kernel<<<1, 32, 0, static_cast<cudaStream_t>(stream)>>>(
        pooled, step + k::kStepPos, delta, (int) s.idx_dim, (int) s.n_rot, (float) k::RopeScaling{}.freq_base);
    return (int) cudaGetLastError();
}

int neuron_qsa_indexer_append_batch(const float* raw, int64_t n, const float* gamma, float eps, float* tail,
                                    float* dead, float* pooled, int32_t* block_pos, int64_t max_cells, void* stream) {
    return guarded([&] {
        const k::QsaIndexerBuffers b{tail, dead, pooled, block_pos};
        k::native_qsa_indexer_append_batch(raw, n, 0, 0, gamma, eps, b, k::qsa_real_shapes(), max_cells,
                                           k::RopeScaling{}, stream);
    });
}

int neuron_qsa_select(const float* pooled, const float* dead, const float* q_idx, const int32_t* step,
                      int64_t max_blocks, int64_t cap, float* scores, int32_t* ids, void* stream) {
    return guarded([&] {
        const k::QsaShapes s = k::qsa_real_shapes();
        k::qsa_block_scores(pooled, dead, q_idx, step, 1, max_blocks, s, scores, stream);
        k::qsa_block_topk(scores, step, 1, max_blocks, cap, s, ids, stream);
    });
}

int neuron_qsa_decode_attn(const float* q, const NeuronKv* kv, const int32_t* page_table, const int32_t* ids,
                           const int32_t* step, int64_t cap, float* scratch, float* attn, void* stream) {
    return guarded([&] {
        const k::QsaAttnPools pools = pools_of(kv, page_table);
        k::qsa_decode_attn_step(q, pools, ids, step, cap, k::qsa_real_shapes(), scratch, attn, stream);
    });
}

int neuron_gate_strided(float* x, const float* gate, int heads, int dim, int gate_stride, void* stream) {
    return guarded([&] {
        const int n = heads * dim;
        gate_strided_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, gate, heads, dim,
                                                                                           gate_stride);
    });
}

int neuron_add_inplace(float* x, const float* y, int n, void* stream) {
    return guarded([&] {
        add_inplace_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n);
    });
}

int neuron_swiglu(const float* gate, const float* up, float* out, int n, void* stream) {
    return guarded([&] {
        swiglu_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(gate, up, out, n);
    });
}

// The router's BF16 projection and one more row, `w_aux` (the shared
// expert's gate) into `y_aux`: one launch where the build has the fused
// kernel (Qwen4-35B-A3B's set), two otherwise. Each row's sum is the
// same either way.
int neuron_bf16_gemv_aux1(const float* x, const uint16_t* w, float* y, int64_t n_in, int64_t n_out,
                          const uint16_t* w_aux, float* y_aux, void* stream) {
    return guarded([&] {
        if (!k::bf16_gemv_fp32_mmvf_multi_aux(x, n_in, w, y, n_out, n_in, n_out, 1, w_aux, y_aux, 1, stream)) {
            k::bf16_gemv_fp32_mmvf(x, w, y, n_in, n_out, stream);
            k::bf16_gemv_fp32_mmvf(x, w_aux, y_aux, n_in, 1, stream);
        }
    });
}

// The routed experts' `k` parts weighted, plus the shared expert's row
// scaled by the sigmoid of its gate logit `gate[0]` (see
// `combine_gated_kernel`). `n_embd` a multiple of 4, every span 16-byte
// aligned.
int neuron_moe_combine_gated(const float* parts, const float* weights, const float* shared, const float* gate,
                             float* output, int64_t n_embd, int64_t k_, void* stream) {
    return guarded([&] {
        const auto misaligned = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) != 0; };
        if (n_embd <= 0 || n_embd % 4 != 0 || k_ < 1 || k_ > 16 || misaligned(parts) || misaligned(shared) ||
            misaligned(output))
            throw std::invalid_argument("combine_gated: unsupported shape or alignment");
        const int64_t n4 = n_embd / 4;
        combine_gated_kernel<<<unsigned((n4 + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<const float4*>(parts), weights, reinterpret_cast<const float4*>(shared), gate,
            reinterpret_cast<float4*>(output), n4, int(k_));
    });
}

int neuron_scale_by_sigmoid(float* x, const float* gate, int n, void* stream) {
    return guarded([&] {
        scale_by_sigmoid_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, gate, n);
    });
}

}  // extern "C"
