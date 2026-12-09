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

#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/moe_fused_iq.hpp"

namespace fused = strata::prefill::fused;
namespace pf = strata::prefill;
namespace k = strata::kernels;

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


// --- a peer card's share of a prompt chunk's experts (#428) -----------

struct PrefillDeviceScope {
    int saved = 0;
    explicit PrefillDeviceScope(int device) {
        cudaGetDevice(&saved);
        cudaSetDevice(device);
    }
    ~PrefillDeviceScope() { cudaSetDevice(saved); }
};

// sum[t] = sum over the token's pairs j the peer kept (an expert id below
// n_expert; `keep_held_kernel` moved the others out of range) of
// w[t, j] * dm[slot[t, j]]: the peer's part of the MoE output, one row per
// token, in FP16 for the trip back (Strata's sums mode sends FP16 too).
__global__ void peer_sum_kernel(__half* __restrict__ sum, const float* __restrict__ dm, const int32_t* __restrict__ ids,
                                const float* __restrict__ w, const int32_t* __restrict__ slot, int n_expert, int k,
                                int64_t n) {
    const int64_t t = blockIdx.x;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < k; ++j) {
            const int64_t pair = t * k + j;
            if ((unsigned) ids[pair] < (unsigned) n_expert) acc += w[pair] * dm[(int64_t) slot[pair] * n + i];
        }
        sum[t * n + i] = __float2half(acc);
    }
}

// The experts the peer computes in a chunk, one bit each. It changes
// every chunk, so it travels as a kernel argument: an upload of it would
// be a copy-engine transfer, queued behind the expert blobs the primary's
// copy engine is streaming.
constexpr int kMaskExperts = 512;
struct ExpertMask {
    unsigned long long bits[kMaskExperts / 64];
};

__host__ __device__ inline bool mask_has(const ExpertMask& m, int e) {
    return (unsigned) e < (unsigned) kMaskExperts && ((m.bits[e >> 6] >> (e & 63)) & 1ull) != 0;
}

ExpertMask mask_of(const uint8_t* theirs, int n_expert) {
    ExpertMask m{};
    for (int e = 0; e < n_expert && e < kMaskExperts; ++e)
        if (theirs[e] != 0) m.bits[e >> 6] |= 1ull << (e & 63);
    return m;
}

// The peer keeps the pairs of the experts it computes: every other pair's
// id goes out of range, which the grouping skips (no rows, no tiles), so
// one batch can span experts it does not compute.
__global__ void keep_theirs_kernel(int32_t* __restrict__ ids, ExpertMask theirs, int64_t n, int n_expert) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if ((unsigned) e >= (unsigned) n_expert || !mask_has(theirs, e)) ids[i] = n_expert;
}

// The primary's view of the routing without the peer's pairs: their ids
// out of range (the grouping gives them no rows and slot 0) and their
// weights 0 (so the combine adds nothing for them).
__global__ void mask_theirs_kernel(const int32_t* __restrict__ ids, const float* __restrict__ w, ExpertMask theirs,
                                   int32_t* __restrict__ ids_m, float* __restrict__ w_m, int64_t n, int n_expert) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    const bool peer = (unsigned) e < (unsigned) n_expert && mask_has(theirs, e);
    ids_m[i] = peer ? n_expert : e;
    w_m[i] = peer ? 0.f : w[i];
}

// The peer's sums, read where they land through mapped memory: a
// copy-engine upload to the primary would queue behind the expert blobs
// its copy engine is streaming.
__global__ void add_rows_kernel(float* __restrict__ dst, const __half* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += __half2float(src[i]);
}

unsigned blocks_for(int64_t n) { return (unsigned) ((n + 255) / 256); }

// The most slices a chunk's peer work is split into, and the fewest
// tokens worth a slice of their own.
constexpr int kMaxSlices = 8;
constexpr int64_t kMinSliceTokens = 1024;

struct PeerPrefill {
    void* peer = nullptr;
    int dev = -1;
    int64_t cap = 0, n = 0, n_ff = 0;
    int k = 0, n_expert = 0;
    // A chunk's tokens go to the peer in up to `slices` slices, each
    // through three stages on streams of their own: rows in, experts,
    // sums out. Slice i's experts run while slice i + 1's rows arrive
    // and slice i - 1's sums leave, and the primary adds each slice's
    // sums as they land (NEURON_PEER_PREFILL_SLICES, default 4; 1 runs
    // the stages back to back).
    int slices = 1;
    // on the peer
    float *w = nullptr, *dm = nullptr;
    __half* sum = nullptr;
    int32_t *ids = nullptr, *slot = nullptr, *src = nullptr;
    void *xa = nullptr, *group = nullptr, *ha = nullptr;
    cudaStream_t stream = nullptr;  // the experts
    cudaStream_t up = nullptr;      // the rows in
    cudaStream_t back = nullptr;    // the sums out
    cudaEvent_t landed[kMaxSlices] = {};  // slice i's rows are on the peer
    cudaEvent_t summed[kMaxSlices] = {};  // slice i's sums are in `sum`
    cudaEvent_t done[kMaxSlices] = {};    // slice i's sums are in host memory
    // the last launch's slices: token offsets, `count + 1` of them
    int count = 0;
    int64_t at[kMaxSlices + 1] = {};
    // on the primary: the stream that copies the chunk's rows out beside
    // the compute stream
    cudaStream_t out = nullptr;
    cudaEvent_t ready = nullptr;          // the compute stream has the rows quantized
    cudaEvent_t in[kMaxSlices] = {};      // slice i's rows are in host memory
    // the sums brought into this card's memory by a copy engine
    // (`neuron_peer_prefill_pull`), for an add that reads them there
    __half* d_sum = nullptr;
    cudaEvent_t pulled[kMaxSlices] = {};  // slice i's sums are in `d_sum`
    bool pulling = false;                 // the last launch's sums were pulled
    // pinned host memory: the rows in the kernels' int8 form (uploaded by
    // the peer's own copy engine, which streams nothing else), and the
    // sums, mapped, which the primary reads where they land
    uint8_t* h_xa = nullptr;
    __half* h_sum = nullptr;
    float* h_w = nullptr;
    int32_t* h_ids = nullptr;
};

void close_peer_prefill(PeerPrefill* p) {
    if (p->out) {
        cudaStreamSynchronize(p->out);
        cudaStreamDestroy(p->out);
    }
    if (p->ready) cudaEventDestroy(p->ready);
    for (cudaEvent_t e : p->in)
        if (e) cudaEventDestroy(e);
    for (cudaEvent_t e : p->pulled)
        if (e) {
            cudaEventSynchronize(e);
            cudaEventDestroy(e);
        }
    if (p->d_sum) cudaFree(p->d_sum);
    if (p->dev >= 0) {
        PrefillDeviceScope scope(p->dev);
        for (cudaStream_t st : {p->up, p->stream, p->back})
            if (st) cudaStreamSynchronize(st);
        void* bufs[] = {p->w, p->dm, p->sum, p->ids, p->slot, p->src, p->xa, p->group, p->ha};
        for (void* b : bufs)
            if (b) cudaFree(b);
        for (int i = 0; i < kMaxSlices; ++i)
            for (cudaEvent_t e : {p->landed[i], p->summed[i], p->done[i]})
                if (e) cudaEventDestroy(e);
        for (cudaStream_t st : {p->up, p->stream, p->back})
            if (st) cudaStreamDestroy(st);
    }
    void* hosts[] = {p->h_xa, p->h_w, p->h_sum, p->h_ids};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
    cudaGetLastError();
    delete p;
}
}  // namespace

// int8 KV codes back to FP16 values, in the pools' order: one FP16 scale
// per 64 consecutive values.
__global__ void kv_q8_dequant_kernel(const int8_t* __restrict__ q, const __half* __restrict__ scale,
                                     __half* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half((float) q[i] * __half2float(scale[i / 64]));
}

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

// From strata_shim.cu: the peer tier.
int neuron_peer_device(void* handle);
const unsigned long long* neuron_peer_layer_row(void* handle, int layer, int on_device);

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

/// `n` values of a projection stored as `ggml_type` to FP16 for the
/// prompt GEMMs: Q8_0 on the kernel above, any other type the
/// i-quant kernels read on theirs (whole 256-value superblocks).
/// Returns 2 for a type or size neither takes.
int neuron_prefill_dequant_f16(int ggml_type, const void* src, int64_t n, uint16_t* out, void* stream) {
    if (ggml_type == 8) return neuron_prefill_dequant_q8_0_f16(src, n, out, stream);
    if (!k::iq_supported(ggml_type) || n % 256 != 0) return 2;
    return guarded([&] { k::iq_dequant_f16(ggml_type, src, n, out, stream); });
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

// gr_write, then the next half's gr_norm_rs over the rows just written:
// the same bits as the two, without reading R back.
int neuron_prefill_gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld,
                                    const float* w_norm_next, float eps, float* rs, uint16_t* xn16, int64_t T,
                                    void* stream) {
    return guarded([&] { pf::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream); });
}

// The up projection with gr_mix_r as its epilogue, `gated` never
// written. `*launched` is 0 when the card cannot run it (before sm_80),
// and nothing was queued.
int neuron_prefill_gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs,
                            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T,
                            void* stream, int* launched) {
    return guarded([&] {
        *launched = pf::gr_upmix(lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T, stream) ? 1 : 0;
    });
}

// Whether `neuron_prefill_gr_upmix` launches on the current device (sm_80+).
int neuron_prefill_gr_upmix_supported() {
    int dev = 0, major = 0;
    const bool ok = cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8;
    cudaGetLastError();
    return ok ? 1 : 0;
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

// ---- the QSA mixer over a chunk (N3 of #428), on the decode engine's
// caches: FP16 K/V in pages of 4 cells behind its page table, and the
// indexer's tail / dead / pooled keys. Rotary at plain positions, with
// the decode path's (default) scaling.

int neuron_prefill_rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts,
                                 const float* w, int64_t T, int64_t heads, int64_t dim, float eps, int64_t pos0,
                                 void* stream) {
    return guarded([&] {
        pf::rms_rope_rows(in, in_ts, in_hs, out, out_ts, w, T, heads, dim, eps, pos0, k::RopeScaling{}, stream);
    });
}

int neuron_prefill_kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table,
                             const NeuronKv* kv, void* stream) {
    return guarded([&] {
        pf::kv_append(K, V, T, pos0, page_table, k::qsa_real_shapes().page_size, kv->k16, kv->v16, kv->kq, kv->vq,
                      kv->ks, kv->vs, stream);
    });
}

int neuron_kv_q8_dequant(const int8_t* q, const uint16_t* scale, uint16_t* out, int64_t n, void* stream) {
    kv_q8_dequant_kernel<<<blocks_for(n), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q, reinterpret_cast<const __half*>(scale), reinterpret_cast<__half*>(out), n);
    return (int) cudaGetLastError();
}

/// The per-query step entries of cells pos0 .. pos0 + T - 1, host-side:
/// `steps` holds 4 * T int32.
void neuron_prefill_qsa_steps(int32_t* steps, int64_t pos0, int64_t T) {
    const k::QsaShapes s = k::qsa_real_shapes();
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pos = pos0 + t, n_kv = pos + 1;
        int32_t* e = steps + t * k::kStepCount;
        e[k::kStepPos] = (int32_t) pos;
        e[k::kStepNKv] = (int32_t) n_kv;
        e[k::kStepNBid] = (int32_t) (n_kv / s.idx_block);
        e[k::kStepWidth] = (int32_t) k::qsa_selection_width(n_kv, s);
    }
}

int neuron_prefill_indexer_append(const float* raw, int64_t T, int64_t pos0, const float* gamma, float eps, float* tail,
                                  float* dead, float* pooled, int32_t* block_pos, int64_t max_cells, void* stream) {
    return guarded([&] {
        const k::QsaIndexerBuffers b{tail, dead, pooled, block_pos};
        k::native_qsa_indexer_append_batch(raw, T, pos0, 0, gamma, eps, b, k::qsa_real_shapes(), max_cells,
                                           k::RopeScaling{}, stream);
    });
}

/// The selection of `nq` consecutive queries: block scores (tensor cores
/// where they run), then each query's top cells. `active` is the last
/// query's n_bid + 1.
int neuron_prefill_qsa_select(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                              int64_t nq, int64_t max_blocks, int64_t cap, float* scores, int32_t* ids, int64_t active,
                              void* stream) {
    return guarded([&] {
        const k::QsaShapes s = k::qsa_real_shapes();
        if (!k::qsa_block_scores_tc(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active))
            k::qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active);
        k::qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active);
    });
}

int neuron_prefill_qsa_attn(const float* q, const NeuronKv* kv, const int32_t* page_table, const int32_t* ids,
                            const int32_t* steps, int64_t cap, float* attn, int64_t n_q, void* stream) {
    return guarded([&] {
        const k::QsaAttnPools pools = pools_of(kv, page_table);
        if (!k::qsa_prompt_attn_batch(q, pools, ids, steps, cap, k::qsa_real_shapes(), attn, n_q, stream))
            throw std::runtime_error("the tensor-core prompt attention does not take this geometry");
    });
}

int neuron_prefill_gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    return guarded([&] { pf::gate_attn(attn, q_full, out16, T, stream); });
}

int neuron_prefill_copy(void* dst, const void* src, uint64_t bytes, void* stream) {
    return guarded([&] {
        const cudaError_t e =
            cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    });
}

/// Installs (or, with null, removes) the current device's M-RoPE table:
/// a device int32 [cells][3] of (t, h, w). While set, every rotary
/// kernel reads the position it is given as a cell index and rotates
/// pair i at tab[cell * 3 + i % 3] (strata/kernels/mrope.hpp). Kernels
/// take the pointer at launch, so a captured graph keeps the one it saw.
void neuron_mrope_table_set(const int32_t* table) { k::mrope_table_set(table); }

/// R[t, c, :] = e[t, :] for every stream: a chunk's embeddings into the residual.
int neuron_prefill_gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    return guarded([&] { pf::gr_broadcast(e, R, T, stream); });
}


/// Opens a peer card's share of the prompt path over the peer tier
/// `peer`: buffers on that card for chunks of up to `cap` tokens, `k`
/// experts each. Null if the card cannot run the fused kernels for these
/// types, or on any failure. Closed with `neuron_peer_prefill_close`.
void* neuron_peer_prefill_open(void* peer, int64_t cap, int k, int64_t n, int64_t n_ff, int n_expert, int gu_type,
                               int d_type) {
    if (peer == nullptr || cap <= 0 || k <= 0) return nullptr;
    auto* p = new PeerPrefill();
    p->peer = peer;
    p->cap = cap;
    p->k = k;
    p->n = n;
    p->n_ff = n_ff;
    p->n_expert = n_expert;
    const int64_t rows = cap * k;
    p->slices = 4;
    if (const char* v = std::getenv("NEURON_PEER_PREFILL_SLICES"); v != nullptr && std::atoi(v) > 0)
        p->slices = std::atoi(v) < kMaxSlices ? std::atoi(v) : kMaxSlices;
    bool ok = cudaEventCreateWithFlags(&p->ready, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < kMaxSlices; ++i)
        ok = cudaEventCreateWithFlags(&p->in[i], cudaEventDisableTiming) == cudaSuccess &&
             cudaEventCreateWithFlags(&p->pulled[i], cudaEventDisableTiming) == cudaSuccess;
    ok = ok && cudaMalloc(&p->d_sum, (size_t) cap * n * 2) == cudaSuccess;
    ok = ok && cudaStreamCreateWithFlags(&p->out, cudaStreamNonBlocking) == cudaSuccess;
    p->dev = neuron_peer_device(peer);
    {
        PrefillDeviceScope scope(p->dev);
        ok = ok && fused::native_supported(gu_type, d_type);
        ok = ok && cudaMalloc(&p->w, (size_t) rows * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->ids, (size_t) rows * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->slot, (size_t) rows * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->src, (size_t) rows * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->xa, fused::act_bytes(cap, n)) == cudaSuccess;
        ok = ok && cudaMalloc(&p->group, fused::group_bytes(rows, n_expert)) == cudaSuccess;
        ok = ok && cudaMalloc(&p->ha, fused::act_bytes(rows, n_ff)) == cudaSuccess;
        ok = ok && cudaMalloc(&p->dm, (size_t) rows * n * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->sum, (size_t) cap * n * 2) == cudaSuccess;
        for (cudaStream_t* st : {&p->up, &p->stream, &p->back})
            ok = ok && cudaStreamCreateWithFlags(st, cudaStreamNonBlocking) == cudaSuccess;
        for (int i = 0; ok && i < kMaxSlices; ++i)
            for (cudaEvent_t* e : {&p->landed[i], &p->summed[i], &p->done[i]})
                ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    }
    // Portable, and the sums also mapped: under unified addressing their
    // host pointer is the device pointer on both cards.
    const unsigned flags = cudaHostAllocPortable, mapped = flags | cudaHostAllocMapped;
    ok = ok && cudaHostAlloc((void**) &p->h_xa, fused::act_bytes(cap, n), flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_w, (size_t) rows * 4, flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_ids, (size_t) rows * 4, flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_sum, (size_t) cap * n * 2, mapped) == cudaSuccess;
    if (!ok) {
        close_peer_prefill(p);
        return nullptr;
    }
    return p;
}

/// Queues the peer's share of `layer` for `t` tokens: `xa` (the t rows in
/// the kernels' int8 form, `neuron_prefill_quantize_act`), `ids` and `w`
/// (t x k) on the primary, ready on `stream`. `theirs[e]`
/// (host, one byte per expert) says whether the peer computes expert e
/// in this chunk: one it holds that the chunk routes to.
/// It leaves one sum row per token for `neuron_peer_prefill_add`. The geometry is the
/// layer's, as for `neuron_prefill_experts`.
int neuron_peer_prefill_launch(void* handle, int layer, const void* xa, const int32_t* ids, const float* w, int64_t t,
                               const uint8_t* theirs, int gu_type, int d_type, size_t gu_row, size_t d_row,
                               size_t up_off, size_t down_off, void* stream) {
    auto* p = static_cast<PeerPrefill*>(handle);
    if (t <= 0 || t > p->cap) {
        g_last_error = "peer prefill chunk out of range";
        return -1;
    }
    const unsigned long long* row = neuron_peer_layer_row(p->peer, layer, 0);
    if (row == nullptr) {
        g_last_error = "the peer holds no experts of this layer";
        return -1;
    }
    if (p->n_expert > kMaskExperts) {
        g_last_error = "more experts than a peer mask holds";
        return -1;
    }
    for (int e = 0; e < p->n_expert; ++e)
        if (theirs[e] != 0 && row[e] == 0ull) {
            g_last_error = "the peer was given an expert it does not hold";
            return -1;
        }
    const ExpertMask mask = mask_of(theirs, p->n_expert);
    return guarded([&] {
        const int64_t n = p->n, kk = p->k;
        // Slices of at least kMinSliceTokens tokens, as even as they come.
        int count = (int) ((t + kMinSliceTokens - 1) / kMinSliceTokens);
        count = count < p->slices ? count : p->slices;
        p->count = count;
        p->pulling = false;
        for (int i = 0; i <= count; ++i) p->at[i] = t * i / count;
        // The copies out run on their own stream, so this card's own
        // experts start at once. Nothing here is rewritten before the
        // adds, which wait for the peer, which waits for these.
        auto s0 = static_cast<cudaStream_t>(stream);
        cudaEventRecord(p->ready, s0);
        cudaStreamWaitEvent(p->out, p->ready, 0);
        for (int i = 0; i < count; ++i) {
            const int64_t a = p->at[i], ts = p->at[i + 1] - a;
            const size_t xo = fused::act_bytes(a, n), xb = fused::act_bytes(ts, n);
            cudaMemcpyAsync(p->h_xa + xo, (const uint8_t*) xa + xo, xb, cudaMemcpyDeviceToHost, p->out);
            cudaMemcpyAsync(p->h_ids + a * kk, ids + a * kk, (size_t) (ts * kk) * 4, cudaMemcpyDeviceToHost, p->out);
            cudaMemcpyAsync(p->h_w + a * kk, w + a * kk, (size_t) (ts * kk) * 4, cudaMemcpyDeviceToHost, p->out);
            cudaEventRecord(p->in[i], p->out);
        }
        {  // the peer's part, on the peer
            PrefillDeviceScope scope(p->dev);
            const int ne = p->n_expert;
            const fused::NativeGeom g{gu_type, d_type, gu_row, d_row, up_off, down_off};
            // Only its experts have rows, so batches run over consecutive
            // ids from the first to the last; an expert without rows takes
            // any device pointer, never read.
            int first = ne, last = -1;
            for (int e = 0; e < ne; ++e)
                if (theirs[e] != 0) {
                    first = first < e ? first : e;
                    last = e;
                }
            for (int i = 0; i < count; ++i) {
                const int64_t a = p->at[i], ts = p->at[i + 1] - a, rows = ts * kk;
                const size_t xo = fused::act_bytes(a, n), xb = fused::act_bytes(ts, n);
                uint8_t* xa_s = (uint8_t*) p->xa + xo;
                int32_t* ids_s = p->ids + a * kk;
                float* w_s = p->w + a * kk;
                cudaStreamWaitEvent(p->up, p->in[i], 0);
                cudaMemcpyAsync(xa_s, p->h_xa + xo, xb, cudaMemcpyHostToDevice, p->up);
                cudaMemcpyAsync(ids_s, p->h_ids + a * kk, (size_t) rows * 4, cudaMemcpyHostToDevice, p->up);
                cudaMemcpyAsync(w_s, p->h_w + a * kk, (size_t) rows * 4, cudaMemcpyHostToDevice, p->up);
                cudaEventRecord(p->landed[i], p->up);
                // The experts, over the slice alone: the grouping's tables,
                // `ha` and `dm` are the stream's, one slice at a time.
                cudaStream_t s = p->stream;
                cudaStreamWaitEvent(s, p->landed[i], 0);
                keep_theirs_kernel<<<blocks_for(rows), 256, 0, s>>>(ids_s, mask, rows, ne);
                fused::group(ids_s, rows, p->k, ne, p->group, p->slot, p->src, s);
                fused::want_dm_f16(false);
                for (int e0 = first; e0 <= last; e0 += fused::kMaxBatch) {
                    fused::Batch b;
                    b.e0 = e0;
                    b.e1 = e0 + fused::kMaxBatch < last + 1 ? e0 + fused::kMaxBatch : last + 1;
                    for (int e = b.e0; e < b.e1; ++e)
                        b.blob[e - b.e0] = theirs[e] != 0 ? (const uint8_t*) row[e] : (const uint8_t*) p->dm;
                    fused::experts_native(b, g, ne, rows, p->group, xa_s, p->src, p->ha, p->dm, s);
                }
                peer_sum_kernel<<<(unsigned) ts, 256, 0, s>>>(p->sum + a * n, p->dm, ids_s, w_s, p->slot, ne, p->k, n);
                cudaEventRecord(p->summed[i], s);
                cudaStreamWaitEvent(p->back, p->summed[i], 0);
                cudaMemcpyAsync(p->h_sum + a * n, p->sum + a * n, (size_t) (ts * n) * 2, cudaMemcpyDeviceToHost, p->back);
                cudaEventRecord(p->done[i], p->back);
            }
        }
    });
}

/// Adds the peer's sums of the last launch to `bo` (t x n f32 on the
/// primary), after the work on `stream` and the peer's.
int neuron_peer_prefill_add(void* handle, float* bo, int64_t t, void* stream) {
    auto* p = static_cast<PeerPrefill*>(handle);
    if (t <= 0 || t > p->cap) {
        g_last_error = "peer prefill chunk out of range";
        return -1;
    }
    if (t != p->at[p->count]) {
        g_last_error = "peer prefill add for a chunk the last launch did not cover";
        return -1;
    }
    return guarded([&] {
        // Slice by slice, as each lands: the early slices are added while
        // the peer still computes the later ones.
        auto s0 = static_cast<cudaStream_t>(stream);
        for (int i = 0; i < p->count; ++i) {
            const int64_t a = p->at[i] * p->n, len = (p->at[i + 1] - p->at[i]) * p->n;
            cudaStreamWaitEvent(s0, p->pulling ? p->pulled[i] : p->done[i], 0);
            add_rows_kernel<<<blocks_for(len), 256, 0, s0>>>(bo + a, (p->pulling ? p->d_sum : p->h_sum) + a, len);
        }
        p->pulling = false;
    });
}

/// Queues, on `copy` (a stream of this card), the copies of the last
/// launch's sums into this card's memory, slice by slice as each lands, so
/// `neuron_peer_prefill_add` reads them from device memory instead of
/// across the bus from the compute stream. Queue it on the stream that
/// carries this card's expert copies, after the layer's own copies and
/// before the next layer's: that stream's order decides which waits
/// (`NEURON_PEER_PREFILL_PULL=0` leaves the sums where they land).
int neuron_peer_prefill_pull(void* handle, void* copy) {
    auto* p = static_cast<PeerPrefill*>(handle);
    static const bool off = [] {
        const char* v = std::getenv("NEURON_PEER_PREFILL_PULL");
        return v != nullptr && v[0] == '0' && v[1] == '\0';
    }();
    if (off) return 0;
    return guarded([&] {
        auto cs = static_cast<cudaStream_t>(copy);
        for (int i = 0; i < p->count; ++i) {
            const int64_t a = p->at[i] * p->n, len = (p->at[i + 1] - p->at[i]) * p->n;
            cudaStreamWaitEvent(cs, p->done[i], 0);
            cudaMemcpyAsync(p->d_sum + a, p->h_sum + a, (size_t) len * 2, cudaMemcpyHostToDevice, cs);
            cudaEventRecord(p->pulled[i], cs);
        }
        p->pulling = true;
    });
}

/// The routing of `rows` pairs without the peer's: `ids_m` and `w_m` are
/// `ids` and `w` with every pair whose expert is marked in `theirs` (one
/// device byte per expert) moved out of range and weighted 0. Group and
/// combine over them, and this card's batches can span the peer's experts.
int neuron_prefill_mask_theirs(const int32_t* ids, const float* w, const uint8_t* theirs, int32_t* ids_m, float* w_m,
                               int64_t rows, int n_expert, void* stream) {
    if (n_expert > kMaskExperts) {
        g_last_error = "more experts than a peer mask holds";
        return -1;
    }
    const ExpertMask mask = mask_of(theirs, n_expert);
    return guarded([&] {
        if (rows > 0)
            mask_theirs_kernel<<<blocks_for(rows), 256, 0, (cudaStream_t) stream>>>(ids, w, mask, ids_m, w_m, rows,
                                                                                   n_expert);
    });
}

void neuron_peer_prefill_close(void* handle) {
    if (handle != nullptr) close_peer_prefill(static_cast<PeerPrefill*>(handle));
}

}  // extern "C"



