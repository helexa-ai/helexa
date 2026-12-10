//! FFI to the expert kernels vendored from Strata (`vendor/strata`).
//!
//! Pointers are device addresses unless a parameter says otherwise, and
//! `stream` is a CUDA stream handle (null for the default stream).

use std::ffi::{c_char, c_void};

/// A QSA layer's K/V cache, as the shims take it: FP16 values (`k16`,
/// `v16`) or int8 codes with an FP16 scale per 64 values (`kq`, `vq`,
/// `ks`, `vs`), the pointers of the other form null. Page layout
/// `[page][kv_head][cell][head_dim]`; the scales `[...][head_dim / 64]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct NeuronKv {
    pub k16: *mut u16,
    pub v16: *mut u16,
    pub kq: *mut i8,
    pub vq: *mut i8,
    pub ks: *mut u16,
    pub vs: *mut u16,
}

pub use crate::harness::arch::qwen4_exp::config::Geometry;

/// The kernel set for a shape.
pub fn kernels(geometry: Geometry) -> &'static Kernels {
    match geometry {
        Geometry::FlashNext => &FLASH_NEXT,
        Geometry::Q4Lite => &Q4_LITE,
    }
}

thread_local! {
    static CURRENT: std::cell::Cell<Geometry> = const { std::cell::Cell::new(Geometry::FlashNext) };
}

/// The geometry this thread's kernel calls go to.
pub fn current_geometry() -> Geometry {
    CURRENT.with(|c| c.get())
}

/// Sends this thread's kernel calls to `geometry`'s set until the
/// returned guard drops, when the previous choice comes back. A model
/// enters its own geometry at every entry point that reaches a kernel.
#[must_use = "the geometry reverts when the guard drops"]
pub fn enter(geometry: Geometry) -> GeometryScope {
    GeometryScope(CURRENT.with(|c| c.replace(geometry)))
}

/// See [`enter`].
pub struct GeometryScope(Geometry);

impl Drop for GeometryScope {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.0));
    }
}

/// Declares every kernel entry point once and generates: the two
/// extern blocks (the second set's symbols carry `build.rs`'s `q4l_`
/// prefix), a table of function pointers per geometry, and a function
/// of each name that calls the current geometry's entry.
macro_rules! kernels {
    ($(
        $(#[$meta:meta])*
        pub fn $name:ident($($arg:ident: $ty:ty),* $(,)?) $(-> $ret:ty)?;
    )*) => {
        // The C signatures, whatever their length.
        #[allow(clippy::too_many_arguments)]
        mod flash_next_ffi {
            #[allow(unused_imports)]
            use super::*;
            unsafe extern "C" {
                $(pub fn $name($($arg: $ty),*) $(-> $ret)?;)*
            }
        }
        // The C signatures, whatever their length.
        #[allow(clippy::too_many_arguments)]
        mod q4_lite_ffi {
            #[allow(unused_imports)]
            use super::*;
            unsafe extern "C" {
                $(
                    #[link_name = concat!("q4l_", stringify!($name))]
                    pub fn $name($($arg: $ty),*) $(-> $ret)?;
                )*
            }
        }
        /// One geometry's kernel entry points.
        pub struct Kernels {
            $(pub $name: unsafe extern "C" fn($($ty),*) $(-> $ret)?,)*
        }
        /// Flash-Next's kernels.
        pub static FLASH_NEXT: Kernels = Kernels { $($name: flash_next_ffi::$name,)* };
        /// Qwen4-35B-A3B's kernels.
        pub static Q4_LITE: Kernels = Kernels { $($name: q4_lite_ffi::$name,)* };
        $(
            $(#[$meta])*
            ///
            /// # Safety
            /// As the kernel entry point it forwards to, in the current
            /// geometry's set ([`enter`]).
            #[inline]
            // The C signature's arguments, however many.
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                // SAFETY: the caller's obligations are the entry point's.
                unsafe { (kernels(current_geometry()).$name)($($arg),*) }
            }
        )*
    };
}

kernels! {
    /// Parity of two real experts against a CPU recomputation. Returns 0
    /// on success.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_strata_expert_probe(
        path: *const c_char,
        gu: i32,
        down: i32,
        gate_off: u64,
        up_off: u64,
        down_off: u64,
        first_expert: i32,
        tokens: i32,
        relative_error: *mut f64,
        kernel_ms: *mut f64,
    ) -> i32;
    pub fn neuron_strata_pinned_alloc(bytes: usize) -> *mut c_void;
    pub fn neuron_strata_pinned_free(p: *mut c_void);
    /// Queues a copy on `stream`. `pinned_src` must stay unchanged until
    /// the stream has passed it. Returns the CUDA status.
    pub fn neuron_strata_copy_to_device(
        dst: *mut c_void,
        pinned_src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    /// Queues `count` copies on `stream` in one call: `sizes[i]` bytes
    /// from `pinned_srcs[i]` to `dsts[i]`, in no order among themselves.
    /// The sources must stay unchanged until the stream has passed them;
    /// the arrays are read during the call. Returns the CUDA status.
    pub fn neuron_strata_copy_batch_to_device(
        dsts: *const *mut c_void,
        pinned_srcs: *const *const c_void,
        sizes: *const usize,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
    /// Page-locked host memory mapped into the device's address space,
    /// or null. Freed with `neuron_strata_pinned_free`.
    pub fn neuron_strata_host_alloc_mapped(bytes: usize) -> *mut c_void;
    /// The device address of mapped host memory, or 0.
    pub fn neuron_strata_host_device_ptr(host: *mut c_void) -> u64;
    /// Queues `*entry = value` on `stream`. Returns the CUDA status.
    pub fn neuron_strata_table_set(entry: *mut u64, value: u64, stream: *mut c_void) -> i32;
    /// Builds the grouped expert kernel's arrays from one layer's
    /// routing (`ids`, `w`: rows x k) and its expert address table.
    /// Experts whose entry equals `host_table`'s are given arena slots
    /// and listed in `miss_src`; a null `host_table` disables that.
    /// Returns the CUDA status, or -1 for too many experts.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_strata_route_groups(
        ids: *const u32,
        w: *const f32,
        rows: i32,
        k: i32,
        table: *const u64,
        host_table: *const u64,
        arena: u64,
        blob_bytes: u64,
        n_experts: i32,
        skip: u64,
        grp_ptr: *mut u64,
        grp_start: *mut i32,
        n_groups: *mut i32,
        ent_dst: *mut i32,
        ent_tok: *mut i32,
        w_out: *mut f32,
        miss_src: *mut u64,
        n_miss: *mut i32,
        owner: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    /// One token's routing in one launch: the router top-k of `logits`
    /// into `ids` and `weights` (the router kernels' bits), the group
    /// arrays `neuron_strata_route_groups` would build from them, and the
    /// ids into `usage` when it is not null. 512 experts top 10 or 256
    /// top 8; returns the CUDA status, or -1 for another shape.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_strata_route_plan_one(
        logits: *const f32,
        n_experts: i32,
        k: i32,
        ids: *mut i32,
        weights: *mut f32,
        table: *const u64,
        host_table: *const u64,
        arena: u64,
        blob_bytes: u64,
        skip: u64,
        grp_ptr: *mut u64,
        grp_start: *mut i32,
        n_groups: *mut i32,
        ent_dst: *mut i32,
        ent_tok: *mut i32,
        w_out: *mut f32,
        miss_src: *mut u64,
        n_miss: *mut i32,
        owner: *mut i32,
        usage: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    /// Opens a second card's expert tier on `device` (see the shim's
    /// `PeerTier`): `layers` layers of `experts` experts, with each layer's
    /// formats and blob size, and room for `max_entries` routed outputs
    /// per call. Null on failure. Closed with `neuron_peer_close`.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_peer_open(
        device: i32,
        layers: i32,
        experts: i32,
        max_entries: i32,
        n_embd: i64,
        n_ff: i64,
        gu_types: *const i32,
        d_types: *const i32,
        blob_bytes: *const u64,
    ) -> *mut c_void;
    /// Free memory on `device` in bytes, 0 on error.
    pub fn neuron_peer_free_bytes(device: i32) -> usize;
    /// The number of CUDA devices, 0 on error. Creates no context.
    pub fn neuron_device_count() -> i32;
    /// `device`'s compute capability and total memory, without creating
    /// a context. Returns the CUDA status.
    pub fn neuron_device_props(
        device: i32,
        major: *mut i32,
        minor: *mut i32,
        total: *mut usize,
    ) -> i32;
    /// Copies `n` experts of `layer` from its pinned store at `host_base`
    /// onto the peer, once per layer. Returns the CUDA status (-1: bad
    /// arguments).
    pub fn neuron_peer_load_layer(
        handle: *mut c_void,
        layer: i32,
        ids: *const i32,
        n: i32,
        host_base: *const c_void,
    ) -> i32;
    /// Queues the peer's share of `layer` after the work on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_peer_launch(
        handle: *mut c_void,
        layer: i32,
        x: *const f32,
        ids: *const u32,
        w: *const f32,
        rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Makes `stream` wait for the peer and copies its rows into `parts`
    /// where `owner` (from the route kernel) marks them the peer's.
    pub fn neuron_peer_join(
        handle: *mut c_void,
        owner: *const i32,
        parts: *mut f32,
        rows: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_peer_held(handle: *mut c_void) -> i64;
    pub fn neuron_peer_bytes(handle: *mut c_void) -> usize;
    pub fn neuron_peer_close(handle: *mut c_void);
    /// Copies the first `*n_miss` of `src`'s blobs (`bytes` each) to
    /// consecutive slots at `dst`; `cap` bounds the launch.
    pub fn neuron_strata_gather_blobs(
        src: *const u64,
        n_miss: *const i32,
        cap: i32,
        dst: u64,
        bytes: u64,
        stream: *mut c_void,
    ) -> i32;
    /// `cudaGetLastError`: the error of the most recent failing call,
    /// cleared by reading.
    pub fn neuron_strata_last_error() -> i32;
    /// Queues a kernel copying `n` 32-bit words (`dst` may be the device
    /// address of mapped pinned host memory).
    pub fn neuron_strata_copy_words(
        dst: *mut u32,
        src: *const u32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Queues a device-to-host copy into pinned memory.
    pub fn neuron_strata_copy_to_host(
        pinned_dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_strata_event_new() -> *mut c_void;
    pub fn neuron_strata_event_record(event: *mut c_void, stream: *mut c_void) -> i32;
    pub fn neuron_strata_event_sync(event: *mut c_void) -> i32;
    pub fn neuron_strata_event_free(event: *mut c_void);
    pub fn neuron_strata_expert_supported(gu_type: i32, d_type: i32, n_embd: i64, n_ff: i64)
    -> i32;
    pub fn neuron_strata_row_bytes(ggml_type: i32, n: i64) -> usize;
    pub fn neuron_strata_expert_bytes(gu_type: i32, d_type: i32, n_embd: i64, n_ff: i64) -> usize;
    pub fn neuron_strata_expert_scratch_bytes(cap_entries: i64, n_ff: i64) -> usize;
    pub fn neuron_strata_quantize_q8_1(
        x: *const f32,
        n_rows: i64,
        n_cols: i64,
        y: *mut c_void,
        stream: *mut c_void,
    );
    /// Whether `neuron_strata_mmvq` takes weights of `ggml_type`.
    pub fn neuron_strata_mmvq_supported(ggml_type: i32) -> i32;
    /// `y[c][r] = W[r] . x[c]` for `ncols` q8_1 activation rows.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_strata_mmvq(
        ggml_type: i32,
        w: *const c_void,
        x_q8_1: *const c_void,
        y: *mut f32,
        n_in: i32,
        n_out: i32,
        ncols: i32,
        stream: *mut c_void,
    );
    pub fn neuron_strata_dequant_f32(
        ggml_type: i32,
        src: *const c_void,
        n: i64,
        dst: *mut f32,
        stream: *mut c_void,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_strata_expert_grouped(
        gu_type: i32,
        d_type: i32,
        n_embd: i64,
        n_ff: i64,
        grp_ptr: *const u64,
        grp_start: *const i32,
        n_groups: *const i32,
        ent_dst: *const i32,
        ent_tok: *const i32,
        cap_groups: i64,
        cap_entries: i64,
        x_q8_1: *const c_void,
        scratch: *mut c_void,
        out: *mut f32,
        stream: *mut c_void,
    );

    // ---- the native decode engine's kernels (#427): see engine_shim.cu.
    // Each returns 0, a CUDA error code, or -1 with a message from
    // `neuron_engine_last_error`.
    pub fn neuron_engine_last_error() -> *const c_char;
    pub fn neuron_engine_configure();
    pub fn neuron_gr_workspace_bytes(n_embd: i64, hc: i64, hc_lr: i64) -> usize;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gr_read(
        residual: *const f32,
        w_norm: *const f32,
        w_down: *const u16,
        w_up: *const u16,
        w_inject: *const u16,
        eps: f32,
        n_embd: i64,
        hc: i64,
        hc_lr: i64,
        workspace: *mut c_void,
        mixed: *mut f32,
        inject: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// `neuron_gr_read` with `q8_down` and `q8_up` in Q8_0.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gr_read_q8(
        residual: *const f32,
        w_norm: *const f32,
        q8_down: *const c_void,
        q8_up: *const c_void,
        w_inject: *const u16,
        q8_inject: *const c_void,
        eps: f32,
        n_embd: i64,
        hc: i64,
        hc_lr: i64,
        workspace: *mut c_void,
        mixed: *mut f32,
        inject: *mut f32,
        q8_mixed: *mut c_void,
        q8_cnt: *mut u32,
        q8_written: *mut i32,
        bo_prev: *const f32,
        inj_prev: *const f32,
        r_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// `n_blocks` Q8_0 blocks to BF16.
    pub fn neuron_hc_dequant_q8_0(
        q8: *const c_void,
        bf16: *mut u16,
        n_blocks: i64,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gr_write(
        residual: *const f32,
        block_out: *const f32,
        inject: *const f32,
        n_embd: i64,
        hc: i64,
        hc_lr: i64,
        residual_out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gdn_conv_l2(
        history: *mut f32,
        qkv: *const f32,
        conv_w: *const f32,
        h: *mut f32,
        channels: i32,
        qk_heads: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gdn_ab(
        x: *const f32,
        w_alpha: *const u16,
        w_beta: *const u16,
        dt: *const f32,
        ssm_a: *const f32,
        gate: *mut f32,
        beta: *mut f32,
        n_embd: i32,
        h_v: i32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_gdn_step_norm(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        gate: *const f32,
        beta: *const f32,
        z: *const f32,
        gamma: *const f32,
        eps: f32,
        y: *mut f32,
        h_k: i32,
        h_v: i32,
        stream: *mut c_void,
    ) -> i32;
    /// `y = W x` for a Q6_K `w` (`n_out` rows of `n_in`): `x` is
    /// quantized to q8_1 into `xq` (`n_in / 32` blocks of 36 bytes) first.
    pub fn neuron_head_q6k(
        x: *const f32,
        w: *const c_void,
        xq: *mut c_void,
        y: *mut f32,
        n_in: i64,
        n_out: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_bf16_gemv(
        x: *const f32,
        w: *const u16,
        y: *mut f32,
        n_in: i64,
        n_out: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_router_topk(
        logits: *const f32,
        ids: *mut i32,
        weights: *mut f32,
        n_expert: i32,
        k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_moe_combine(
        parts: *const f32,
        weights: *const f32,
        shared: *const f32,
        output: *mut f32,
        n_embd: i64,
        k: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_swiglu(
        gate: *const f32,
        up: *const f32,
        out: *mut f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_scale_by_sigmoid(
        x: *mut f32,
        gate: *const f32,
        n: i32,
        stream: *mut c_void,
    ) -> i32;
    /// [`neuron_bf16_gemv`] of `w` (`n_out` rows) into `y`, and of the
    /// single row `w_aux` into `y_aux`, in one launch where the kernel
    /// set has it.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_bf16_gemv_aux1(
        x: *const f32,
        w: *const u16,
        y: *mut f32,
        n_in: i64,
        n_out: i64,
        w_aux: *const u16,
        y_aux: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// [`neuron_moe_combine`] with the shared row scaled by the sigmoid
    /// of `gate[0]` first, bitwise [`neuron_scale_by_sigmoid`] then the
    /// combine. `n_embd` a multiple of 4; spans 16-byte aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_moe_combine_gated(
        parts: *const f32,
        weights: *const f32,
        shared: *const f32,
        gate: *const f32,
        output: *mut f32,
        n_embd: i64,
        k: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_append_rows(
        src_a: *const f32,
        src_b: *const f32,
        dst_a: *mut f32,
        dst_b: *mut f32,
        pos: *const i32,
        width: i32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_decode_attn(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        pos: *const i32,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        scale: f32,
        gate: *const f32,
        gate_stride: i32,
        out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_norm_rope(
        x: *const f32,
        in_stride: i32,
        gamma: *const f32,
        out: *mut f32,
        rows: i32,
        head_dim: i32,
        n_rot: i32,
        eps: f32,
        positions: *const i32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_embed_rows(
        ggml_type: i32,
        table: *const c_void,
        row_bytes: usize,
        tokens: *const i32,
        n_tok: i64,
        n_embd: i64,
        out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// A greedy step's token from `logits` (`vocab` f32, penalised in
    /// place): `n_ops` `PenaltyOp`s at `ops` and the token at `out`,
    /// both pinned host memory the kernel reads and writes directly.
    pub fn neuron_greedy_pick(
        logits: *mut f32,
        vocab: i32,
        ops: *const c_void,
        n_ops: i32,
        repeat: f32,
        out: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_repeat_row(
        src: *const f32,
        dst: *mut f32,
        n: i32,
        times: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_add_inplace(x: *mut f32, y: *const f32, n: i32, stream: *mut c_void) -> i32;
    /// Strata's PLE block after its two projections, for one token:
    /// `result = hidden + gated + silu(conv(normalized))`. `result` may be
    /// `hidden`; `key`, `normalized`, `gate`, `gated`, `conv` are scratch
    /// (`normalized` is left holding this token's conv input).
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_ple_postops(
        projected_key: *const f32,
        hidden: *const f32,
        value: *const f32,
        history: *const f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_f16: *const u16,
        key: *mut f32,
        normalized: *mut f32,
        gate: *mut f32,
        gated: *mut f32,
        conv: *mut f32,
        result: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// The widest selection QSA can return: Strata's 2,048-cell budget
    /// plus a partial block.
    pub fn neuron_qsa_cap() -> i64;
    pub fn neuron_qsa_attn_scratch_floats(cap: i64) -> u64;
    /// Appends this step's K and V (f32) to the fp16 paged pools, at the
    /// position in `step` (Strata's QSA step: pos, n_kv, n_bid, width).
    pub fn neuron_qsa_kv_append(
        kv: *const NeuronKv,
        page_table: *const i32,
        step: *const i32,
        k: *const f32,
        v: *const f32,
        stream: *mut c_void,
    ) -> i32;
    /// Appends this step's raw indexer key: the raw tail, and on a block's
    /// completion its pooled, normed, rotated key. A block is rotated at
    /// `pos_base` plus its first cell's index.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_qsa_indexer_append(
        raw: *const f32,
        step: *const i32,
        pos_base: i32,
        gamma: *const f32,
        eps: f32,
        tail: *mut f32,
        dead: *mut f32,
        pooled: *mut f32,
        block_pos: *mut i32,
        max_cells: i64,
        stream: *mut c_void,
    ) -> i32;
    /// After an append that completed a block, rotates its pooled key by
    /// `delta` more positions (#314). Returns the CUDA status.
    pub fn neuron_qsa_block_shift(
        pooled: *mut f32,
        step: *const i32,
        delta: i32,
        stream: *mut c_void,
    ) -> i32;
    /// `n` raw keys from position 0, as `n` single appends would leave
    /// the buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_qsa_indexer_append_batch(
        raw: *const f32,
        n: i64,
        gamma: *const f32,
        eps: f32,
        tail: *mut f32,
        dead: *mut f32,
        pooled: *mut f32,
        block_pos: *mut i32,
        max_cells: i64,
        stream: *mut c_void,
    ) -> i32;
    /// Block scores and the top-k cells, ascending, into `ids`.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_qsa_select(
        pooled: *const f32,
        dead: *const f32,
        q_idx: *const f32,
        step: *const i32,
        max_blocks: i64,
        cap: i64,
        scores: *mut f32,
        ids: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    /// Split-K attention of `q` over the selected cells of the pools.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_qsa_decode_attn(
        q: *const f32,
        kv: *const NeuronKv,
        page_table: *const i32,
        ids: *const i32,
        step: *const i32,
        cap: i64,
        scratch: *mut f32,
        attn: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    /// `x[h * dim + d] *= sigmoid(gate[h * gate_stride + d])`.
    pub fn neuron_gate_strided(
        x: *mut f32,
        gate: *const f32,
        heads: i32,
        dim: i32,
        gate_stride: i32,
        stream: *mut c_void,
    ) -> i32;
    /// [`neuron_ple_postops`] over `t` prompt tokens at once, the history
    /// advanced past them: `key` (normalized in place) and `hidden` (the
    /// result) `t` rows of `hc * n`, `value` `t` rows of `n`; the rest
    /// scratch (`query_norm`, `gated`: `t * hc * n`, `gate`: `t * hc`).
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_ple_postops_batch(
        key: *mut f32,
        hidden: *mut f32,
        value: *const f32,
        history: *mut f32,
        norm_key: *const f32,
        norm_query: *const f32,
        norm_conv: *const f32,
        conv1d_f16: *const u16,
        query_norm: *mut f32,
        gated: *mut f32,
        gate: *mut f32,
        t: i32,
        stream: *mut c_void,
    ) -> i32;
    /// Shifts PLE's row-fastest conv history by one and appends `normalized`.
    pub fn neuron_ple_history_advance(
        hist: *mut f32,
        normalized: *const f32,
        channels: i32,
        stream: *mut c_void,
    ) -> i32;

    // ---- the native prefill's kernels (#428): see prefill_shim.cu.
    // Each returns 0, a CUDA error code, or -1 with a message from
    // `neuron_prefill_last_error`.
    pub fn neuron_prefill_last_error() -> *const c_char;
    pub fn neuron_prefill_configure();
    pub fn neuron_prefill_experts_supported(gu_type: i32, d_type: i32) -> i32;
    pub fn neuron_prefill_act_bytes(rows: i64, cols: i64) -> usize;
    pub fn neuron_prefill_group_bytes(n: i64, n_expert: i32) -> usize;
    pub fn neuron_prefill_max_batch() -> i32;
    pub fn neuron_prefill_quantize_act(
        x: *const f32,
        rows: i64,
        cols: i64,
        xa: *mut c_void,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_route(
        logits: *const f32,
        ids: *mut i32,
        weights: *mut f32,
        t: i64,
        n_expert: i64,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_prefill_group(
        ids: *const i32,
        n: i64,
        k: i32,
        n_expert: i32,
        scratch: *mut c_void,
        slot: *mut i32,
        src: *mut i32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_prefill_experts(
        blobs: *const *const u8,
        e0: i32,
        e1: i32,
        gu_type: i32,
        d_type: i32,
        gu_row: usize,
        d_row: usize,
        up_off: usize,
        down_off: usize,
        n_expert: i32,
        n: i64,
        scratch: *const c_void,
        xa: *const c_void,
        src: *const i32,
        ha: *mut c_void,
        dm: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_prefill_moe_combine(
        dm: *const f32,
        slot: *const i32,
        w: *const f32,
        shared: *const f32,
        sg: *const f32,
        bo: *mut f32,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    /// A peer card's share of the prompt path over the peer tier `peer`
    /// (from `neuron_peer_open`), for chunks of up to `cap` tokens of `k`
    /// experts. Null if that card cannot run the fused kernels for these
    /// types, or on failure. Closed with `neuron_peer_prefill_close`.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_peer_prefill_open(
        peer: *mut c_void,
        cap: i64,
        k: i32,
        n: i64,
        n_ff: i64,
        n_expert: i32,
        gu_type: i32,
        d_type: i32,
    ) -> *mut c_void;
    /// Queues the peer's share of `layer` for `t` tokens (`xa`, the rows in
    /// the int8 form `neuron_prefill_quantize_act` writes, and `ids`, `w`,
    /// on the primary, ready on `stream`): the experts marked in `theirs`
    /// (one host byte per expert; each must be one the peer holds), summed
    /// per token.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_peer_prefill_launch(
        handle: *mut c_void,
        layer: i32,
        xa: *const c_void,
        ids: *const i32,
        w: *const f32,
        t: i64,
        theirs: *const u8,
        gu_type: i32,
        d_type: i32,
        gu_row: usize,
        d_row: usize,
        up_off: usize,
        down_off: usize,
        stream: *mut c_void,
    ) -> i32;
    /// Adds the peer's sums of its last launch to `bo` (`t` rows), after
    /// the work on `stream` and the peer's.
    pub fn neuron_peer_prefill_add(
        handle: *mut c_void,
        bo: *mut f32,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    /// Queues on `copy` (a stream of the primary) the copies of the last
    /// launch's sums into the primary's memory, for the add to read
    /// there. Between the launch and its add.
    pub fn neuron_peer_prefill_pull(handle: *mut c_void, copy: *mut c_void) -> i32;
    pub fn neuron_peer_prefill_close(handle: *mut c_void);
    /// `ids_m`, `w_m`: the `rows` pairs of `ids`, `w` with each pair whose
    /// expert is marked in `theirs` (one host byte per expert, at most 512;
    /// read at the call, passed to the kernel by value) moved out of range
    /// and weighted 0.
    pub fn neuron_prefill_mask_theirs(
        ids: *const i32,
        w: *const f32,
        theirs: *const u8,
        ids_m: *mut i32,
        w_m: *mut f32,
        rows: i64,
        n_expert: i32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_dequant_q8_0_f16(
        blocks: *const c_void,
        n: i64,
        out: *mut u16,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_dequant_f16(
        ggml_type: i32,
        src: *const c_void,
        n: i64,
        out: *mut u16,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_to_f16(x: *const f32, y: *mut u16, n: i64, stream: *mut c_void) -> i32;
    pub fn neuron_prefill_to_bf16(x: *const f32, y: *mut u16, n: i64, stream: *mut c_void) -> i32;
    pub fn neuron_prefill_swiglu_pair(
        gate: *const f32,
        up: *const f32,
        h16: *mut u16,
        rows: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gr_norm_rs(
        r: *const f32,
        w_norm: *const f32,
        eps: f32,
        rs: *mut f32,
        xn16: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gr_silu(
        lo: *const f32,
        lo16: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gr_mix_r(
        r: *const f32,
        rs: *const f32,
        w_norm: *const f32,
        gated: *const f32,
        mixed: *mut f32,
        mixed16: *mut u16,
        mixed_h: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gr_write(
        r: *mut f32,
        bo: *const f32,
        inj: *const f32,
        inj_ld: i64,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    /// `neuron_prefill_gr_write`, then `neuron_prefill_gr_norm_rs` of the
    /// next half (`w_norm_next`) over the rows written: the same bits.
    #[allow(clippy::too_many_arguments)]
    pub fn neuron_prefill_gr_write_norm_rs(
        r: *mut f32,
        bo: *const f32,
        inj: *const f32,
        inj_ld: i64,
        w_norm_next: *const f32,
        eps: f32,
        rs: *mut f32,
        xn16: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    /// The read's up projection with `neuron_prefill_gr_mix_r` as its
    /// epilogue; `*launched` is 0 where the card cannot run it.
    #[allow(clippy::too_many_arguments)]
    /// 1 when `neuron_prefill_gr_upmix` launches on the current device.
    pub fn neuron_prefill_gr_upmix_supported() -> i32;
    pub fn neuron_prefill_gr_upmix(
        lo16: *const u16,
        w_up: *const u16,
        r: *const f32,
        rs: *const f32,
        w_norm: *const f32,
        mixed: *mut f32,
        mixed16: *mut u16,
        mixed_h: *mut u16,
        t: i64,
        stream: *mut c_void,
        launched: *mut i32,
    ) -> i32;
    pub fn neuron_prefill_gdn_gates(
        ab: *const f32,
        dt: *const f32,
        ssm_a: *const f32,
        gate: *mut f32,
        beta: *mut f32,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gdn_conv(
        history: *mut f32,
        qkv: *const f32,
        conv_w: *const f32,
        h: *mut f32,
        t: i64,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gdn_recurrence(
        state: *mut f32,
        h: *const f32,
        gate: *const f32,
        beta: *const f32,
        z: *const f32,
        gamma: *const f32,
        eps: f32,
        y: *mut f32,
        y16: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_rms_rope_rows(
        input: *const f32,
        in_ts: i64,
        in_hs: i64,
        out: *mut f32,
        out_ts: i64,
        w: *const f32,
        t: i64,
        heads: i64,
        dim: i64,
        eps: f32,
        pos0: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_kv_append(
        k: *const f32,
        v: *const f32,
        t: i64,
        pos0: i64,
        page_table: *const i32,
        kv: *const NeuronKv,
        stream: *mut c_void,
    ) -> i32;
    /// `n` int8 KV codes to FP16 values, one FP16 scale per 64.
    pub fn neuron_kv_q8_dequant(
        q: *const i8,
        scale: *const u16,
        out: *mut u16,
        n: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_qsa_steps(steps: *mut i32, pos0: i64, t: i64);
    pub fn neuron_prefill_indexer_append(
        raw: *const f32,
        t: i64,
        pos0: i64,
        gamma: *const f32,
        eps: f32,
        tail: *mut f32,
        dead: *mut f32,
        pooled: *mut f32,
        block_pos: *mut i32,
        max_cells: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_qsa_select(
        pooled: *const f32,
        dead: *const f32,
        q_idx: *const f32,
        steps: *const i32,
        nq: i64,
        max_blocks: i64,
        cap: i64,
        scores: *mut f32,
        ids: *mut i32,
        active: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_qsa_attn(
        q: *const f32,
        kv: *const NeuronKv,
        page_table: *const i32,
        ids: *const i32,
        steps: *const i32,
        cap: i64,
        attn: *mut f32,
        n_q: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_gate_attn(
        attn: *const f32,
        q_full: *const f32,
        out16: *mut u16,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_prefill_copy(
        dst: *mut c_void,
        src: *const c_void,
        bytes: u64,
        stream: *mut c_void,
    ) -> i32;
    pub fn neuron_mrope_table_set(table: *const i32);
    pub fn neuron_prefill_gr_broadcast(
        e: *const f32,
        r: *mut f32,
        t: i64,
        stream: *mut c_void,
    ) -> i32;
}
