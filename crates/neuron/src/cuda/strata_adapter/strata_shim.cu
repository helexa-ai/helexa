// C ABI over the vendored Strata expert kernels (`vendor/strata`).
//
// Rust cannot name the C++ layout struct or its default arguments, so
// every call here takes the expert's formats and rebuilds the layout.

#include <cfloat>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "strata/kernels/iq_kernels.hpp"

namespace k = strata::kernels;

namespace {

__global__ void table_set_kernel(unsigned long long* entry, unsigned long long value) { *entry = value; }

// Turns one layer's routing, `ids`/`w` (rows x k, row-major), into the
// grouped kernel's arrays. Groups are the routed experts in ascending id,
// entries within a group in ascending token, and each token's k outputs
// are ranked by ascending expert id: the order the host-side builder
// uses, so the arithmetic downstream is unchanged.
constexpr int kMaxExperts = 1024;
/// The routing kernel's one block.
constexpr int kRouteThreads = 256;

// An expert whose table entry is its host copy is a miss: it gets the
// next arena slot, and `miss_src` records where the gather copies it
// from. With `host_table` null every expert is read where the table says.
//
// An expert whose table entry equals `skip` is computed on another card:
// it gets no group, but its weight is still written and its outputs keep
// their place in the token's ranking. `owner[dst]`, when given, says who
// computes each output: kOwnHere, kOwnOther (skipped) or kOwnNone.
constexpr int32_t kOwnHere = 0;
constexpr int32_t kOwnOther = 1;
constexpr int32_t kOwnNone = 2;

__global__ void route_groups_kernel(const uint32_t* ids, const float* w, int rows, int k,
                                    const unsigned long long* table, const unsigned long long* host_table,
                                    unsigned long long arena, unsigned long long blob_bytes, int n_experts,
                                    unsigned long long skip, unsigned long long* grp_ptr, int32_t* grp_start,
                                    int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok, float* w_out,
                                    unsigned long long* miss_src, int32_t* n_miss, int32_t* owner) {
    __shared__ int counts[kMaxExperts];
    __shared__ int base[kMaxExperts];
    const int entries = rows * k;
    for (int i = threadIdx.x; i < n_experts; i += blockDim.x) counts[i] = 0;
    if (owner != nullptr)
        for (int i = threadIdx.x; i < entries; i += blockDim.x) owner[i] = kOwnNone;
    __syncthreads();
    for (int e = threadIdx.x; e < entries; e += blockDim.x) {
        const uint32_t x = ids[e];
        if (x < (uint32_t) n_experts) atomicAdd(&counts[x], 1);
    }
    __syncthreads();
    // The groups, in ascending expert id: each thread takes a run of
    // kPerThread experts, and a block-wide exclusive scan of each run's
    // (entries, groups, misses) gives every expert its place. Serial on
    // one thread this was most of the kernel's time: a dependent global
    // read of the table for every expert, every layer of every token.
    constexpr int kPerThread = kMaxExperts / kRouteThreads;
    const int first = threadIdx.x * kPerThread;
    unsigned long long at[kPerThread];
    bool active[kPerThread], miss[kPerThread];
    int run_off = 0, run_g = 0, run_m = 0;
    for (int j = 0; j < kPerThread; ++j) {
        const int x = first + j;
        active[j] = false;
        miss[j] = false;
        if (x >= n_experts) continue;
        const int c = counts[x];
        if (c > 0) {
            at[j] = table[x];
            active[j] = at[j] != skip;
            miss[j] = active[j] && host_table != nullptr && at[j] == host_table[x];
        }
        if (active[j]) {
            run_off += c;
            ++run_g;
            run_m += miss[j];
        }
    }
    __shared__ int warp_sums[3][kRouteThreads / 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc_off = run_off, inc_g = run_g, inc_m = run_m;
    for (int d = 1; d < 32; d <<= 1) {
        const int o = __shfl_up_sync(0xffffffffu, inc_off, d);
        const int gg = __shfl_up_sync(0xffffffffu, inc_g, d);
        const int mm = __shfl_up_sync(0xffffffffu, inc_m, d);
        if (lane >= d) {
            inc_off += o;
            inc_g += gg;
            inc_m += mm;
        }
    }
    if (lane == 31) {
        warp_sums[0][warp] = inc_off;
        warp_sums[1][warp] = inc_g;
        warp_sums[2][warp] = inc_m;
    }
    __syncthreads();
    int off = inc_off - run_off, g = inc_g - run_g, m = inc_m - run_m;
    for (int w2 = 0; w2 < warp; ++w2) {
        off += warp_sums[0][w2];
        g += warp_sums[1][w2];
        m += warp_sums[2][w2];
    }
    for (int j = 0; j < kPerThread; ++j) {
        const int x = first + j;
        if (x >= n_experts) break;
        base[x] = off;
        if (!active[j]) continue;
        if (miss[j]) {
            grp_ptr[g] = arena + (unsigned long long) m * blob_bytes;
            miss_src[m] = at[j];
            ++m;
        } else {
            grp_ptr[g] = at[j];
        }
        grp_start[g] = off;
        ++g;
        off += counts[x];
    }
    if (threadIdx.x == kRouteThreads - 1) {
        // The last thread ends holding every group's and miss's count.
        grp_start[g] = off;
        *n_groups = g;
        if (n_miss != nullptr) *n_miss = m;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < entries; e += blockDim.x) {
        const int t = e / k;
        const uint32_t x = ids[e];
        if (x >= (uint32_t) n_experts) continue;
        int pos = base[x];
        for (int tt = 0; tt < t; ++tt)
            for (int jj = 0; jj < k; ++jj) pos += ids[tt * k + jj] == x;
        int r = 0;
        for (int jj = 0; jj < k; ++jj) r += ids[t * k + jj] < x;
        const int dst = t * k + r;
        w_out[dst] = w[e];
        const bool here = table[x] != skip;
        if (owner != nullptr) owner[dst] = here ? kOwnHere : kOwnOther;
        if (!here) continue;
        ent_dst[pos] = dst;
        ent_tok[pos] = t;
    }
}

// One decode token's routing in one warp: the router's top-k, then the
// plan route_groups_kernel would build from it, then the ids for the
// expert tier's usage counts. Three launches become one, on the critical
// path of every MoE layer.
//
// The top-k is the vendored router's (`route_topk` and Flash-Next's
// pinned `route` in native_router.cu) operation for operation: the
// softmax over all experts, the -FLT_MAX for NaN, the lowest id on a tie,
// the selected sum accumulated by winning lane, the 6.1e-5 floor. So the
// ids and weights are its bits. With one token and distinct ids the plan
// is route_groups_kernel's: an entry's output slot is its expert's rank
// in ascending id, groups follow ascending id among the experts computed
// here, one entry each, and misses take arena slots in the same order.
__device__ __forceinline__ float route_warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float route_warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}

template <int NE, int K>
__global__ void __launch_bounds__(32) route_plan_one_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
    const unsigned long long* __restrict__ table, const unsigned long long* __restrict__ host_table,
    unsigned long long arena, unsigned long long blob_bytes, unsigned long long skip,
    unsigned long long* __restrict__ grp_ptr, int32_t* __restrict__ grp_start, int32_t* __restrict__ n_groups,
    int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok, float* __restrict__ w_out,
    unsigned long long* __restrict__ miss_src, int32_t* __restrict__ n_miss, int32_t* __restrict__ owner,
    uint32_t* __restrict__ usage) {
    static_assert(NE % 32 == 0 && K <= 32, "experts in whole warps, at most 32 picks");
    constexpr int V = NE / 32;
    const int lane = threadIdx.x;
    float values[V];
#pragma unroll
    for (int i = 0; i < V; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < V; ++i) maximum = max(maximum, values[i]);
    maximum = route_warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / route_warp_sum(sum);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = -1;   // lane r < K: the expert of rank r
    for (int rank = 0; rank < K; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < V; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if ((expert & 31) == lane) {
            values[expert / 32] = -INFINITY;
            selected_sum += best;
        }
        if (rank == lane) {
            selected = best;
            mine = expert;
        }
    }
    selected_sum = max(route_warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    const float weight = selected * inverse_selected_sum;

    // The plan. Each lane r < K holds one entry; the ranks below come from
    // comparing ids across the K lanes.
    const bool entry = lane < K;
    const unsigned long long at = entry ? table[mine] : 0ull;
    const bool here = entry && at != skip;
    const bool miss = here && host_table != nullptr && at == host_table[mine];
    int dst = 0, g = 0, m = 0;
#pragma unroll
    for (int j = 0; j < K; ++j) {
        const int other = __shfl_sync(0xffffffffu, mine, j);
        const bool other_here = __shfl_sync(0xffffffffu, here, j);
        const bool other_miss = __shfl_sync(0xffffffffu, miss, j);
        const bool below = other < mine;
        dst += below;
        g += below && other_here;
        m += below && other_miss;
    }
    const int groups = __popc(__ballot_sync(0xffffffffu, here));
    const int misses = __popc(__ballot_sync(0xffffffffu, miss));
    if (entry) {
        ids[lane] = mine;
        weights[lane] = weight;
        w_out[dst] = weight;
        if (owner != nullptr) owner[dst] = here ? kOwnHere : kOwnOther;
        if (usage != nullptr) usage[lane] = (uint32_t) mine;
        if (here) {
            if (miss) {
                grp_ptr[g] = arena + (unsigned long long) m * blob_bytes;
                miss_src[m] = at;
            } else {
                grp_ptr[g] = at;
            }
            grp_start[g] = g;
            ent_dst[g] = dst;
            ent_tok[g] = 0;
        }
    }
    if (lane == 0) {
        grp_start[groups] = groups;
        *n_groups = groups;
        if (n_miss != nullptr) *n_miss = misses;
    }
}

// Copies blob `blockIdx.x` of the miss list into the arena, the grid's
// y dimension splitting each blob. Blocks past `*n_miss` do nothing, so
// the launch has a fixed shape whatever the routing was.
constexpr int kGatherSplit = 16;

__global__ void gather_blobs_kernel(const unsigned long long* src, const int32_t* n_miss, unsigned long long dst,
                                    unsigned long long bytes) {
    const int m = blockIdx.x;
    if (m >= *n_miss) return;
    const unsigned long long chunk = ((bytes + kGatherSplit - 1) / kGatherSplit + 15) & ~15ull;
    const unsigned long long lo = (unsigned long long) blockIdx.y * chunk;
    if (lo >= bytes) return;
    const unsigned long long hi = lo + chunk < bytes ? lo + chunk : bytes;
    const uint8_t* from = (const uint8_t*) src[m];
    uint8_t* to = (uint8_t*) (dst + (unsigned long long) m * bytes);
    const bool aligned = ((((unsigned long long) from) | ((unsigned long long) to) | lo) & 15) == 0;
    unsigned long long tail = lo;
    if (aligned) {
        const unsigned long long words = (hi - lo) / 16;
        for (unsigned long long i = threadIdx.x; i < words; i += blockDim.x)
            *(uint4*) (to + lo + i * 16) = *(const uint4*) (from + lo + i * 16);
        tail = lo + words * 16;
    }
    for (unsigned long long t = tail + threadIdx.x; t < hi; t += blockDim.x) to[t] = from[t];
}

// Copies `n` 32-bit words, e.g. into mapped pinned host memory: a kernel
// rather than a memcpy so the copy captures like any other launch.
__global__ void copy_words_kernel(uint32_t* dst, const uint32_t* src, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

}  // namespace

extern "C" {

int neuron_strata_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return k::native_expert_supported(gu_type, d_type, n_embd, n_ff) ? 1 : 0;
}

size_t neuron_strata_row_bytes(int ggml_type, int64_t n) { return k::iq_row_bytes(ggml_type, n); }

size_t neuron_strata_expert_bytes(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    return k::native_expert_layout(gu_type, d_type, n_embd, n_ff).bytes;
}

size_t neuron_strata_expert_scratch_bytes(int64_t cap_entries, int64_t n_ff) {
    return k::native_expert_scratch_bytes(cap_entries, n_ff);
}

void neuron_strata_quantize_q8_1(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    k::quantize_q8_1_rows(x, n_rows, n_cols, y, stream);
}

int neuron_strata_mmvq_supported(int ggml_type) {
    switch (ggml_type) {
        // iq_kernels.cu's STRATA_MMVQ_FMTS.
        case 16: case 17: case 18: case 20: case 21: case 22: case 23: case 29: case 42:
        case 10: case 11: case 12: case 13: case 7: case 6: case 2: case 3: case 8: case 40:
        case 144: case 145: case 146: case 147: case 148: case 149:
            return 1;
        default:
            return 0;
    }
}

void neuron_strata_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        void* stream) {
    k::iq_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, stream);
}

void neuron_strata_dequant_f32(int ggml_type, const void* src, int64_t n, float* dst, void* stream) {
    k::iq_dequant_f32(ggml_type, src, n, dst, stream);
}

void neuron_strata_expert_grouped(int gu_type, int d_type, int64_t n_embd, int64_t n_ff,
                                  const unsigned long long* grp_ptr, const int32_t* grp_start,
                                  const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
                                  int64_t cap_groups, int64_t cap_entries, const void* x_q8_1, void* scratch,
                                  float* out, void* stream) {
    const k::NativeExpertLayout layout = k::native_expert_layout(gu_type, d_type, n_embd, n_ff);
    k::native_expert_grouped(layout, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1,
                             scratch, out, stream);
}

void* neuron_strata_pinned_alloc(size_t bytes) {
    void* p = nullptr;
    return cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess ? p : nullptr;
}

void neuron_strata_pinned_free(void* p) { cudaFreeHost(p); }

int neuron_strata_copy_to_device(void* dst, const void* pinned_src, size_t bytes, void* stream) {
    return cudaMemcpyAsync(dst, pinned_src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
}

// Many host-to-device copies in one call. Queued one by one, copies past
// the driver's queue depth (about a thousand) each wait for an earlier one
// to finish, so the host is held for the transfer; a batch is queued at
// once. Falls back to single copies where the driver has no batch call.
int neuron_strata_copy_batch_to_device(void* const* dsts, const void* const* pinned_srcs, const size_t* sizes,
                                       size_t count, void* stream) {
    if (count == 0) return cudaSuccess;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int device = 0;
    cudaError_t e = cudaGetDevice(&device);
    if (e != cudaSuccess) return e;
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attrs.srcLocHint.type = cudaMemLocationTypeHost;
    attrs.dstLocHint.type = cudaMemLocationTypeDevice;
    attrs.dstLocHint.id = device;
    size_t first = 0;
    e = cudaMemcpyBatchAsync(dsts, pinned_srcs, sizes, count, &attrs, &first, 1, s);
    if (e != cudaErrorNotSupported) return e;
    (void) cudaGetLastError();
    for (size_t i = 0; i < count; ++i) {
        e = cudaMemcpyAsync(dsts[i], pinned_srcs[i], sizes[i], cudaMemcpyHostToDevice, s);
        if (e != cudaSuccess) return e;
    }
    return cudaSuccess;
}

void* neuron_strata_host_alloc_mapped(size_t bytes) {
    void* p = nullptr;
    return cudaHostAlloc(&p, bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess ? p : nullptr;
}

unsigned long long neuron_strata_host_device_ptr(void* host) {
    void* d = nullptr;
    return cudaHostGetDevicePointer(&d, host, 0) == cudaSuccess ? (unsigned long long) d : 0ull;
}

int neuron_strata_table_set(unsigned long long* entry, unsigned long long value, void* stream) {
    table_set_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(entry, value);
    return cudaGetLastError();
}

int neuron_strata_route_groups(const uint32_t* ids, const float* w, int rows, int k, const unsigned long long* table,
                               const unsigned long long* host_table, unsigned long long arena,
                               unsigned long long blob_bytes, int n_experts, unsigned long long skip,
                               unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                               int32_t* ent_tok, float* w_out, unsigned long long* miss_src, int32_t* n_miss,
                               int32_t* owner, void* stream) {
    if (n_experts > kMaxExperts) return -1;
    route_groups_kernel<<<1, kRouteThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        ids, w, rows, k, table, host_table, arena, blob_bytes, n_experts, skip, grp_ptr, grp_start, n_groups,
        ent_dst, ent_tok, w_out, miss_src, n_miss, owner);
    return cudaGetLastError();
}

int neuron_strata_route_plan_one(const float* logits, int n_experts, int k, int32_t* ids, float* weights,
                                 const unsigned long long* table, const unsigned long long* host_table,
                                 unsigned long long arena, unsigned long long blob_bytes, unsigned long long skip,
                                 unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst,
                                 int32_t* ent_tok, float* w_out, unsigned long long* miss_src, int32_t* n_miss,
                                 int32_t* owner, uint32_t* usage, void* stream) {
    const auto st = static_cast<cudaStream_t>(stream);
    if (n_experts == 512 && k == 10) {
        route_plan_one_kernel<512, 10><<<1, 32, 0, st>>>(logits, ids, weights, table, host_table, arena, blob_bytes,
                                                        skip, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, w_out,
                                                        miss_src, n_miss, owner, usage);
    } else if (n_experts == 256 && k == 8) {
        route_plan_one_kernel<256, 8><<<1, 32, 0, st>>>(logits, ids, weights, table, host_table, arena, blob_bytes,
                                                       skip, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, w_out,
                                                       miss_src, n_miss, owner, usage);
    } else {
        return -1;
    }
    return cudaGetLastError();
}

int neuron_strata_gather_blobs(const unsigned long long* src, const int32_t* n_miss, int cap, unsigned long long dst,
                               unsigned long long bytes, void* stream) {
    if (cap <= 0) return 0;
    gather_blobs_kernel<<<dim3((unsigned) cap, kGatherSplit), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, n_miss, dst, bytes);
    return cudaGetLastError();
}

int neuron_strata_last_error() { return cudaGetLastError(); }

int neuron_strata_copy_words(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    copy_words_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, n);
    return cudaGetLastError();
}

int neuron_strata_copy_to_host(void* pinned_dst, const void* src, size_t bytes, void* stream) {
    return cudaMemcpyAsync(pinned_dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream));
}

void* neuron_strata_event_new() {
    cudaEvent_t e = nullptr;
    return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess ? (void*) e : nullptr;
}

int neuron_strata_event_record(void* event, void* stream) {
    return cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream));
}

int neuron_strata_event_sync(void* event) { return cudaEventSynchronize(static_cast<cudaEvent_t>(event)); }

void neuron_strata_event_free(void* event) { cudaEventDestroy(static_cast<cudaEvent_t>(event)); }

}  // extern "C"

// ---------------------------------------------------------------------------
// A second card's expert tier (after Strata's `peer_experts`).
//
// The primary card keeps everything it had. The peer holds a further set of
// experts in its own memory, and for each layer computes the routed outputs
// of the experts it holds while the primary computes the rest. The primary's
// table marks those experts with a sentinel, so its route kernel skips them
// (`skip`), and both cards rank a token's outputs over all k ids, so an output
// has the same place on either card. Without peer-to-peer access the two meet
// in mapped host memory: the primary writes the layer's activations, ids and
// weights there, the peer writes back the rows it computed, and the primary
// copies them into its own output. Ordering is by events between the two
// cards' streams, so the whole exchange can be captured in the primary's
// graph. Every call is made from the primary's thread; each switches to the
// peer and back.

namespace {

struct DeviceScope {
    int saved = 0;
    explicit DeviceScope(int device) {
        cudaGetDevice(&saved);
        cudaSetDevice(device);
    }
    ~DeviceScope() { cudaSetDevice(saved); }
};

struct PeerLayer {
    int gu_type = 0, d_type = 0;
    unsigned long long blob_bytes = 0;
    void* slab = nullptr;
    std::vector<unsigned long long> row;  // host copy of the table row
};

struct PeerTier {
    int device = -1;
    int layers = 0, experts = 0, max_entries = 0;
    int64_t n_embd = 0, n_ff = 0;
    std::vector<PeerLayer> layer;
    unsigned long long* table = nullptr;  // peer: [layers][experts], 0 = not held
    // mapped, portable host memory: in = x | ids | w, out = rows
    float* h_x = nullptr;
    uint32_t* h_ids = nullptr;
    float* h_w = nullptr;
    float* h_out = nullptr;
    // peer device buffers
    unsigned long long* grp_ptr = nullptr;
    int32_t *grp_start = nullptr, *n_groups = nullptr, *ent_dst = nullptr, *ent_tok = nullptr, *owner = nullptr;
    float *w_out = nullptr, *parts = nullptr;
    void *q8 = nullptr, *scratch = nullptr;
    cudaStream_t stream = nullptr;
    cudaEvent_t to_peer = nullptr;    // recorded on the primary
    cudaEvent_t from_peer = nullptr;  // recorded on the peer
    int64_t held = 0;
    size_t bytes = 0;
};

__global__ void peer_stage_kernel(float* hx, uint32_t* hids, float* hw, const float* x, const uint32_t* ids,
                                  const float* w, int n_x, int entries) {
    const int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_x; i += stride) hx[i] = x[i];
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < entries; i += stride) {
        hids[i] = ids[i];
        hw[i] = w[i];
    }
}

// Copies the rows `owner` marks `want` from `src` to `dst`, each `n` floats:
// on the peer its own rows out to host memory, on the primary the peer's
// rows in from there.
__global__ void peer_rows_kernel(float* dst, const float* src, const int32_t* owner, int32_t want, int n) {
    const int row = blockIdx.x;
    if (owner[row] != want) return;
    const size_t at = (size_t) row * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[at + i] = src[at + i];
}

}  // namespace

extern "C" {

void neuron_peer_close(void* handle);

/// Opens a peer tier on `device` for `layers` layers of `experts` experts,
/// `max_entries` (rows x k) routed outputs per call at most. Null on failure.
void* neuron_peer_open(int device, int layers, int experts, int max_entries, int64_t n_embd, int64_t n_ff,
                       const int* gu_types, const int* d_types, const unsigned long long* blob_bytes) {
    if (experts > kMaxExperts) return nullptr;
    auto* p = new PeerTier();
    p->device = device;
    p->layers = layers;
    p->experts = experts;
    p->max_entries = max_entries;
    p->n_embd = n_embd;
    p->n_ff = n_ff;
    p->layer.resize((size_t) layers);
    for (int l = 0; l < layers; ++l) p->layer[l] = PeerLayer{gu_types[l], d_types[l], blob_bytes[l], nullptr, {}};
    const int rows = max_entries;  // at most one row per entry
    bool ok = true;
    {
        DeviceScope scope(device);
        const size_t table_bytes = (size_t) layers * experts * sizeof(unsigned long long);
        ok = ok && cudaMalloc(&p->table, table_bytes) == cudaSuccess;
        ok = ok && cudaMemset(p->table, 0, table_bytes) == cudaSuccess;
        ok = ok && cudaMalloc(&p->grp_ptr, (size_t) max_entries * 8) == cudaSuccess;
        ok = ok && cudaMalloc(&p->grp_start, (size_t) (max_entries + 1) * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->n_groups, 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->ent_dst, (size_t) max_entries * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->ent_tok, (size_t) max_entries * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->owner, (size_t) max_entries * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->w_out, (size_t) max_entries * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->parts, (size_t) max_entries * n_embd * 4) == cudaSuccess;
        ok = ok && cudaMalloc(&p->q8, (size_t) rows * (n_embd / 32) * 36) == cudaSuccess;
        ok = ok && cudaMalloc(&p->scratch, k::native_expert_scratch_bytes(max_entries, n_ff)) == cudaSuccess;
        ok = ok && cudaStreamCreateWithFlags(&p->stream, cudaStreamNonBlocking) == cudaSuccess;
        ok = ok && cudaEventCreateWithFlags(&p->from_peer, cudaEventDisableTiming) == cudaSuccess;
    }
    ok = ok && cudaEventCreateWithFlags(&p->to_peer, cudaEventDisableTiming) == cudaSuccess;
    const unsigned flags = cudaHostAllocMapped | cudaHostAllocPortable;
    ok = ok && cudaHostAlloc((void**) &p->h_x, (size_t) rows * n_embd * 4, flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_ids, (size_t) max_entries * 4, flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_w, (size_t) max_entries * 4, flags) == cudaSuccess;
    ok = ok && cudaHostAlloc((void**) &p->h_out, (size_t) max_entries * n_embd * 4, flags) == cudaSuccess;
    if (!ok) {
        cudaGetLastError();
        neuron_peer_close(p);
        return nullptr;
    }
    return p;
}

/// Free memory on `device`, in bytes (0 on error).
/// The number of CUDA devices, 0 on error. Creates no context.
int neuron_device_count() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return n;
}

/// `device`'s compute capability and total memory, without creating a
/// context on it. Returns the CUDA status.
int neuron_device_props(int device, int* major, int* minor, size_t* total) {
    cudaDeviceProp prop;
    cudaError_t status = cudaGetDeviceProperties(&prop, device);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return (int)status;
    }
    *major = prop.major;
    *minor = prop.minor;
    *total = prop.totalGlobalMem;
    return 0;
}

size_t neuron_peer_free_bytes(int device) {
    DeviceScope scope(device);
    size_t free = 0, total = 0;
    if (cudaMemGetInfo(&free, &total) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    return free;
}

/// Gives the peer `n` experts of `layer`, copied from `host_base` (the
/// layer's pinned store, `blob_bytes` per expert in expert order). Once per
/// layer, before any launch. Returns the CUDA status.
int neuron_peer_load_layer(void* handle, int layer, const int32_t* ids, int n, const void* host_base) {
    auto* p = static_cast<PeerTier*>(handle);
    if (layer < 0 || layer >= p->layers || p->layer[layer].slab != nullptr) return -1;
    if (n <= 0) return 0;
    PeerLayer& L = p->layer[layer];
    DeviceScope scope(p->device);
    cudaError_t e = cudaMalloc(&L.slab, (size_t) n * L.blob_bytes);
    if (e != cudaSuccess) return (int) e;
    std::vector<unsigned long long> row((size_t) p->experts, 0ull);
    for (int i = 0; i < n; ++i) {
        if (ids[i] < 0 || ids[i] >= p->experts) return -1;
        uint8_t* dst = (uint8_t*) L.slab + (size_t) i * L.blob_bytes;
        e = cudaMemcpy(dst, (const uint8_t*) host_base + (size_t) ids[i] * L.blob_bytes, L.blob_bytes,
                       cudaMemcpyHostToDevice);
        if (e != cudaSuccess) return (int) e;
        row[(size_t) ids[i]] = (unsigned long long) dst;
    }
    e = cudaMemcpy(p->table + (size_t) layer * p->experts, row.data(), row.size() * 8, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) return (int) e;
    L.row = std::move(row);
    p->held += n;
    p->bytes += (size_t) n * L.blob_bytes;
    return 0;
}

/// Starts the peer's share of `layer` for `rows` tokens: `x` (rows x n_embd
/// f32), `ids` and `w` (rows x k) on the primary, ready on `stream`.
int neuron_peer_launch(void* handle, int layer, const float* x, const uint32_t* ids, const float* w, int rows, int k,
                       void* stream) {
    auto* p = static_cast<PeerTier*>(handle);
    const int entries = rows * k;
    if (entries > p->max_entries || layer < 0 || layer >= p->layers) return -1;
    const PeerLayer& L = p->layer[layer];
    auto s0 = static_cast<cudaStream_t>(stream);
    peer_stage_kernel<<<8, 256, 0, s0>>>(p->h_x, p->h_ids, p->h_w, x, ids, w, rows * (int) p->n_embd, entries);
    cudaError_t e = cudaEventRecord(p->to_peer, s0);
    if (e != cudaSuccess) return (int) e;
    DeviceScope scope(p->device);
    if ((e = cudaStreamWaitEvent(p->stream, p->to_peer, 0)) != cudaSuccess) return (int) e;
    route_groups_kernel<<<1, 256, 0, p->stream>>>(p->h_ids, p->h_w, rows, k,
                                                   p->table + (size_t) layer * p->experts, nullptr, 0ull, 0ull,
                                                   p->experts, 0ull, p->grp_ptr, p->grp_start, p->n_groups,
                                                   p->ent_dst, p->ent_tok, p->w_out, nullptr, nullptr, p->owner);
    k::quantize_q8_1_rows(p->h_x, rows, p->n_embd, p->q8, p->stream);
    const k::NativeExpertLayout layout = k::native_expert_layout(L.gu_type, L.d_type, p->n_embd, p->n_ff);
    const int64_t cap_groups = entries < p->experts ? entries : p->experts;
    k::native_expert_grouped(layout, p->grp_ptr, p->grp_start, p->n_groups, p->ent_dst, p->ent_tok, cap_groups,
                             entries, p->q8, p->scratch, p->parts, p->stream);
    peer_rows_kernel<<<entries, 256, 0, p->stream>>>(p->h_out, p->parts, p->owner, kOwnHere, (int) p->n_embd);
    if ((e = cudaEventRecord(p->from_peer, p->stream)) != cudaSuccess) return (int) e;
    return (int) cudaGetLastError();
}

/// Waits on `stream` for the peer's share and copies its rows into `parts`
/// (rows x k x n_embd on the primary) where the primary's `owner` says the
/// peer computed them.
int neuron_peer_join(void* handle, const int32_t* owner, float* parts, int rows, int k, void* stream) {
    auto* p = static_cast<PeerTier*>(handle);
    const int entries = rows * k;
    if (entries > p->max_entries) return -1;
    auto s0 = static_cast<cudaStream_t>(stream);
    cudaError_t e = cudaStreamWaitEvent(s0, p->from_peer, 0);
    if (e != cudaSuccess) return (int) e;
    peer_rows_kernel<<<entries, 256, 0, s0>>>(parts, p->h_out, owner, kOwnOther, (int) p->n_embd);
    return (int) cudaGetLastError();
}

/// The peer's CUDA ordinal.
int neuron_peer_device(void* handle) { return static_cast<PeerTier*>(handle)->device; }

/// Layer `layer`'s table row: per expert its blob's address on the peer,
/// 0 where the peer does not hold it. `on_device` picks the peer's copy,
/// else the host's. Null for a layer out of range or never loaded.
const unsigned long long* neuron_peer_layer_row(void* handle, int layer, int on_device) {
    auto* p = static_cast<PeerTier*>(handle);
    if (layer < 0 || layer >= p->layers) return nullptr;
    if (on_device) return p->table + (size_t) layer * p->experts;
    return p->layer[layer].row.empty() ? nullptr : p->layer[layer].row.data();
}

int64_t neuron_peer_held(void* handle) { return static_cast<PeerTier*>(handle)->held; }

size_t neuron_peer_bytes(void* handle) { return static_cast<PeerTier*>(handle)->bytes; }

/// Frees the peer tier. The caller makes sure nothing queued still uses it.
void neuron_peer_close(void* handle) {
    auto* p = static_cast<PeerTier*>(handle);
    if (p == nullptr) return;
    if (p->to_peer) cudaEventDestroy(p->to_peer);
    {
        DeviceScope scope(p->device);
        if (p->stream) cudaStreamSynchronize(p->stream);
        for (PeerLayer& L : p->layer)
            if (L.slab) cudaFree(L.slab);
        void* bufs[] = {p->table, p->grp_ptr, p->grp_start, p->n_groups, p->ent_dst, p->ent_tok,
                        p->owner, p->w_out,   p->parts,     p->q8,       p->scratch};
        for (void* b : bufs)
            if (b) cudaFree(b);
        if (p->from_peer) cudaEventDestroy(p->from_peer);
        if (p->stream) cudaStreamDestroy(p->stream);
    }
    void* hosts[] = {p->h_x, p->h_ids, p->h_w, p->h_out};
    for (void* h : hosts)
        if (h) cudaFreeHost(h);
    cudaGetLastError();
    delete p;
}

}  // extern "C"
