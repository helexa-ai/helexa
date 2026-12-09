# Vendored from Strata

These files are an unmodified subset of [Strata](https://github.com/Niko1221/Strata)
at commit `3f72fa282604d2405e00a73c928c5076bc0c0df0 (v0.2.29)`, kept at their upstream paths so
their relative includes work and so they can be diffed against upstream.

- Strata is MIT licensed. See `LICENSE`.
- Its quantised-block layouts and dot products derive from llama.cpp / ggml, also MIT
  licensed. See `engine/third_party/ggml/LICENSE` and `VERSION.txt`.

To update, copy the same paths from a newer upstream commit and change the commit above.
Update the full include closure along with the sources: each kernel's headers,
and theirs, from the same commit (#429 moved from `6a6db7ff5` to v0.2.29 this way).
`rdna_gr.cu` is AMD's fused hyper-connection read; on CUDA it compiles to the no-op
hooks `fused_gr.cu` calls.

Do not edit these files in place; neuron's adapter is `crates/neuron/src/cuda/strata_adapter/strata_shim.cu`.

## Decode kernels for the native engine (#427)

Added from the same Strata revision for neuron's native qwen4_exp decode
engine, unmodified: `native_gdn`, `native_gdn_preprocess`, `fused_gdn`,
`native_gr_norm`, `native_gr_postops`, `gr`, `native_router`, `native_moe`,
`quantize_act`, `bf16_gemv`, `native_bf16`, `native_ple_postops`,
`native_qsa_indexer`, `qsa`, `qsa_select` and `qsa_decode_attn`
(`engine/src/kernels/cuda/`),
with the headers they include. neuron calls them through
`src/cuda/strata_adapter/engine_shim.cu`.

## Prompt kernels for the native prefill (#428)

Added from the same Strata revision, unmodified: the fused int8 prompt
experts (`moe_fused`, `moe_fused_iq`, `moe_helpers`), the absent stubs
upstream's CUDA build links in their place (`mmq_absent`,
`moe_fp4_tc_absent`, `moe_fp8_mxf_tc_absent`), the batched prompt
kernels (`engine/src/prefill/kernels.cu`), `router_top10` and the QSA
prompt attention (`qsa_prompt_attn`), with the
headers they include. Upstream's HIP-only prompt kernels are not
vendored. neuron calls them through
`src/cuda/strata_adapter/prefill_shim.cu`.

## int8 KV (#423)

Added from the same Strata revision, unmodified: `kv_q8`
(`engine/src/kernels/cuda/`), the decode step's int8 K/V append. The
prompt append and both attention kernels already read and write the int8
form.

## Hyper-connection read with Q8_0 weights (#433)

Added from the same Strata revision, unmodified: `fused_gr` (its
`fused_gr_read_multi` reads the GGUF's Q8_0 hyper-connection projections,
Strata's `STRATA_HC_Q8`). The AMD read and the profiling stamps it
references are stubbed in `engine_shim.cu`.
