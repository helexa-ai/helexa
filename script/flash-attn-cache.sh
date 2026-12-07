#!/bin/env bash
#
# Keep candle-flash-attn's compiled kernels between CUDA jobs.
#
#   script/flash-attn-cache.sh restore   before cargo
#   script/flash-attn-cache.sh save      after a successful cargo build
#
# candle-flash-attn's build script compiles ~70 CUDA files through
# cudaforge, which calls nvcc itself: sccache never sees those compiles,
# and they land in a build directory that is thrown away with the job's
# VM. They are the same every time for a given crate version, compute
# capability, nvcc and CUTLASS commit, and they are most of a CUDA job.
#
# The build script builds in $CANDLE_FLASH_ATTN_BUILD_DIR when it is set,
# and cudaforge keeps a cache file there (.cudaforge_cache.json) that
# skips every object whose source, arch and arguments are unchanged. This
# script saves that directory to the S3 store sccache uses and restores
# it before the next build.
#
# cudaforge records the object paths under the build directory, and the
# CUTLASS include paths under $CUDAFORGE_HOME are part of the arguments it
# hashes, so both must be the same absolute path in every job: set them
# to fixed paths. The kernel sources are named relative to the crate, so
# where $CARGO_HOME puts the crate does not matter.
#
# Environment: CANDLE_FLASH_ATTN_BUILD_DIR, CUDA_COMPUTE_CAP,
# SCCACHE_ENDPOINT, SCCACHE_BUCKET, SCCACHE_REGION, AWS_ACCESS_KEY_ID,
# AWS_SECRET_ACCESS_KEY; optional FLASH_ATTN_CACHE_PREFIX (default
# "flash-attn") and CUDA_HOME (for nvcc, default /usr/local/cuda-13.0).
#
# Best effort by design: a miss, an unreachable store or anything
# unexpected leaves the build to compile the kernels as it always has.
# This script never fails a job.
set -uo pipefail

say() { echo "flash-attn-cache: $*"; }

mode="${1:-}"
build_dir="${CANDLE_FLASH_ATTN_BUILD_DIR:-}"
if [[ -z "${build_dir}" ]]; then
  say "CANDLE_FLASH_ATTN_BUILD_DIR is not set; nothing to do"
  exit 0
fi
# The build script canonicalises the directory and panics if it is
# missing, so it must exist whatever happens below.
mkdir -p "${build_dir}" || exit 0

src=$(find -H "${CARGO_HOME:-$HOME/.cargo}/registry/src" -mindepth 2 -maxdepth 2 \
  -type d -name 'candle-flash-attn-[0-9]*' 2>/dev/null | sort -V | tail -1)
if [[ -z "${src}" ]]; then
  say "candle-flash-attn is not in the cargo registry (run 'cargo fetch' first); skipping"
  exit 0
fi
version="${src##*/candle-flash-attn-}"
commit=$(sed -nE 's/^const CUTLASS_COMMIT: &str = "([0-9a-f]+)";/\1/p' "${src}/build.rs")
nvcc="${CUDA_HOME:-/usr/local/cuda-13.0}/bin/nvcc"
command -v nvcc >/dev/null 2>&1 && nvcc=$(command -v nvcc)
cuda=$("${nvcc}" --version 2>/dev/null | sed -nE 's/.*release ([0-9.]+).*/\1/p')
cap="${CUDA_COMPUTE_CAP:-}"
if [[ -z "${commit}" || -z "${cuda}" || -z "${cap}" ]]; then
  say "could not work out the key (cutlass '${commit}', cuda '${cuda}', cap '${cap}'); skipping"
  exit 0
fi

endpoint="${SCCACHE_ENDPOINT:-}"
bucket="${SCCACHE_BUCKET:-}"
if [[ -z "${endpoint}" || -z "${bucket}" || -z "${AWS_ACCESS_KEY_ID:-}" || -z "${AWS_SECRET_ACCESS_KEY:-}" ]]; then
  say "no S3 store configured; skipping"
  exit 0
fi
key="${FLASH_ATTN_CACHE_PREFIX:-flash-attn}/candle-flash-attn-${version}-sm${cap}-cuda${cuda}-cutlass${commit:0:16}.tar.gz"
url="${endpoint%/}/${bucket}/${key}"
# Sets $status to the HTTP status; succeeds only on 2xx. A 404 is a plain miss,
# anything else (403 on a signing or region mismatch, 000 for no
# connection) is worth reading in the log.
s3() {
  local code
  code=$(curl -sS -o "${out:-/dev/null}" -w '%{http_code}' --max-time 600 --aws-sigv4 "aws:amz:${SCCACHE_REGION:-us-east-1}:s3" \
    --user "${AWS_ACCESS_KEY_ID}:${AWS_SECRET_ACCESS_KEY}" \
    -H "x-amz-content-sha256: UNSIGNED-PAYLOAD" "$@")
  status="${code}"
  [[ "${code}" == 2?? ]]
}

cache_file="${build_dir}/.cudaforge_cache.json"
restored_note="${build_dir}/.flash-attn-restored"

case "${mode}" in
  restore)
    say "key ${key}"
    tmp=$(mktemp) || exit 0
    if ! out="${tmp}" s3 "${url}"; then
      rm -f "${tmp}"
      if [[ "${status}" == 404 ]]; then
        say "miss: the kernels will be compiled and saved after the build"
      else
        say "the store answered HTTP ${status}; compiling the kernels"
      fi
      exit 0
    fi
    if ! tar -xzf "${tmp}" -C "${build_dir}"; then
      rm -f "${tmp}"
      say "the cached archive did not unpack; compiling from scratch"
      find "${build_dir}" -mindepth 1 -delete 2>/dev/null
      exit 0
    fi
    rm -f "${tmp}"
    say "hit: restored $(du -sh "${build_dir}" | cut -f1) into ${build_dir}"
    touch "${restored_note}"
    ;;
  save)
    # cudaforge rewrites its cache file only when it compiled something.
    # After a hit that is a sign the key missed an input; saving the
    # rebuilt kernels fixes the next job instead of letting each one pay.
    if [[ -f "${restored_note}" && ! "${cache_file}" -nt "${restored_note}" ]]; then
      say "restored from the store and used as is; nothing new to save"
      exit 0
    fi
    if [[ ! -f "${cache_file}" || ! -f "${build_dir}/libflashattention.a" ]]; then
      say "no finished kernel build in ${build_dir}; nothing to save"
      exit 0
    fi
    tmp=$(mktemp) || exit 0
    if tar -czf "${tmp}" --exclude=./.flash-attn-restored -C "${build_dir}" . && s3 -T "${tmp}" "${url}"; then
      say "saved $(du -sh "${tmp}" | cut -f1) as ${key}"
    else
      say "could not save ${key} (HTTP ${status:-none}); the next build compiles the kernels again"
    fi
    rm -f "${tmp}"
    ;;
  *)
    echo "usage: $0 restore|save" >&2
    ;;
esac
exit 0
