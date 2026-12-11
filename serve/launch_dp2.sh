#!/usr/bin/env bash
# myQwen4Serve — Optional 3-GPU Asymmetric DP2 Launcher (TP2 on GPUs 0,2 + TP1 on GPU 1)
# Use launch_dp3.sh for peak aggregate throughput and workload isolation; use launch_dp2.sh
# only when prioritizing single-request 200K-500K cold compaction speed on TP2.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

DOCKER_BIN="${DOCKER_BIN:-docker}"
VLLM_IMAGE="${VLLM_IMAGE:?Set VLLM_IMAGE to your Qwen4-capable vLLM Docker image}"
MODEL_DIR="${MODEL_DIR:?Set MODEL_DIR to Qwen4-35B-A3B checkpoint path}"
TOKENIZER_DIR="${TOKENIZER_DIR:-$MODEL_DIR}"
DRAFTER_DIR="${DRAFTER_DIR:?Set DRAFTER_DIR to Qwen4-35B-A3B-DFlash2 checkpoint path}"
SEAL2_OVERLAY="${SEAL2_OVERLAY:?Set SEAL2_OVERLAY to Seal2 HiSparse overlay root}"
SEALKV_SRC="${SEALKV_SRC:?Set SEALKV_SRC to SealKV SM80 source directory}"
SEALKV_BUILD="${SEALKV_BUILD:-$REPO_ROOT/.cache/sealkv-build}"
RESOLVER_SO="${RESOLVER_SO:?Set RESOLVER_SO to compiled qwen4_seal2_resolver.so}"
AMP_PORT="${AMP_PORT:-}"
DFLASH_OV="${DFLASH_OV:-}"

TP2_GPUS="${TP2_GPUS:-0,2}"
TP1_GPU="${TP1_GPU:-1}"
TP2_PORT="${TP2_PORT:-18152}"
TP1_PORT="${TP1_PORT:-18151}"
TP2_HOST_GIB="${TP2_HOST_GIB:-12.8}"
TP1_HOST_GIB="${TP1_HOST_GIB:-12.2}"
TP2_KV_BYTES="${TP2_KV_BYTES:-13958643712}"
TP1_KV_BYTES="${TP1_KV_BYTES:-7516192768}"
SERVED_MODEL="${SERVED_MODEL:-qwen4-35b-a3b}"
CACHE_ROOT="${CACHE_ROOT:-$REPO_ROOT/.cache}"
VLLM_PKG="/usr/local/lib/python3.14/dist-packages/vllm"

ACTION="${1:-status}"

stop_all() {
  echo "[dp2] Stopping myQwen4Serve containers..."
  $DOCKER_BIN rm -f qwen4-swarm-tp2 qwen4-swarm-gpu1 qwen4-dp3-gpu0 qwen4-dp3-gpu1 qwen4-dp3-gpu2 >/dev/null 2>&1 || true
}

show_status() {
  $DOCKER_BIN ps --filter "name=qwen4-" --format "table {{.Names}}\t{{.Status}}"
  nvidia-smi --query-gpu=index,memory.used,memory.free,memory.total,utilization.gpu --format=csv,noheader
  free -h
}

wait_ready() {
  local name="$1" port="$2" timeout="$3" elapsed=0
  while (( elapsed < timeout )); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[dp2] $name (:$port) READY in ${elapsed}s"
      return 0
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  echo "[dp2] ERROR: $name (:$port) timed out after ${timeout}s" >&2
  return 1
}

case "$ACTION" in
  stop)   stop_all; show_status; exit 0 ;;
  status) show_status; exit 0 ;;
  start)  ;;
  *)      echo "Usage: $0 {start|stop|status}" >&2; exit 2 ;;
esac

stop_all
mkdir -p "$SEALKV_BUILD" "$CACHE_ROOT/tp2-triton" "$CACHE_ROOT/tp1-triton"

COMMON_MOUNTS=(
  -v "$MODEL_DIR:/checkpoint:ro"
  -v "$TOKENIZER_DIR:/tokenizer:ro"
  -v "$DRAFTER_DIR:/drafter:ro"
  -v "$REPO_ROOT/kernels/tree_pkg:/opt/tree_opt:ro"
  -v "$REPO_ROOT/kernels/hcfuse.py:/hcfuse/hcfuse.py:ro"
  -v "$REPO_ROOT/kernels/qsa_prepare.py:$VLLM_PKG/models/qwen4_exp/nvidia/ops/qsa_prepare.py:ro"
  -v "$REPO_ROOT/kernels/qsa_indexer.py:$VLLM_PKG/models/qwen4_exp/nvidia/ops/qsa_indexer.py:ro"
  -v "$REPO_ROOT/overlays/gdn_tree.py:$VLLM_PKG/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:ro"
  -v "$REPO_ROOT/overlays/ple_tree.py:$VLLM_PKG/models/qwen4_exp/nvidia/ops/ple.py:ro"
  -v "$REPO_ROOT/overlays/qsa_hisparse_tree.py:$VLLM_PKG/models/qwen4_exp/nvidia/qsa_hisparse.py:ro"
  -v "$REPO_ROOT/overlays/qsa.py:$VLLM_PKG/models/qwen4_exp/nvidia/qsa.py:ro"
  -v "$REPO_ROOT/overlays/types.py:$VLLM_PKG/v1/hisparse/types.py:ro"
  -v "$REPO_ROOT/overlays/common_ngram_embedding.py:$VLLM_PKG/models/qwen4_exp/common/ngram_embedding.py:ro"
  -v "$REPO_ROOT/overlays/dflash2_speculator_dp.py:$VLLM_PKG/v1/worker/gpu/spec_decode/dflash2/speculator.py:ro"
  -v "$REPO_ROOT/overlays/rejection_sampler_tree.py:$VLLM_PKG/v1/worker/gpu/spec_decode/rejection_sampler.py:ro"
  -v "$REPO_ROOT/overlays/model_runner_tree.py:$VLLM_PKG/v1/worker/gpu/model_runner.py:ro"
  -v "$REPO_ROOT/overlays/_skinny_gemm.py:$VLLM_PKG/model_executor/kernels/linear/cute_dsl/_skinny_gemm.py:ro"
  -v "$REPO_ROOT/overlays/skinny_gemm_plans.py:$VLLM_PKG/model_executor/kernels/linear/cute_dsl/skinny_gemm_plans.py:ro"
  -v "$SEAL2_OVERLAY/hisparse/layout.py:$VLLM_PKG/v1/hisparse/layout.py:ro"
  -v "$SEAL2_OVERLAY/hisparse/binding.py:$VLLM_PKG/v1/hisparse/binding.py:ro"
  -v "$SEAL2_OVERLAY/hisparse/coordinator.py:$VLLM_PKG/v1/hisparse/coordinator.py:ro"
  -v "$SEAL2_OVERLAY/hisparse/runtime.py:$VLLM_PKG/v1/hisparse/runtime.py:ro"
  -v "$SEAL2_OVERLAY/connector/worker.py:$VLLM_PKG/distributed/kv_transfer/kv_connector/v1/hisparse/worker.py:ro"
  -v "$SEAL2_OVERLAY/seal2_modules:/seal2-modules:ro"
  -v "$SEALKV_SRC:/sealkv-src:ro"
  -v "$RESOLVER_SO:/seal2-resolver/qwen4_seal2_resolver.so:ro"
  -v "$SEALKV_BUILD:/sealkv-build:rw"
)

if [[ -n "$DFLASH_OV" ]]; then
  COMMON_MOUNTS+=(
    -v "$DFLASH_OV/vllm/model_executor/models/config.py:$VLLM_PKG/model_executor/models/config.py:ro"
    -v "$DFLASH_OV/vllm/models/qwen4_exp/nvidia/model.py:$VLLM_PKG/models/qwen4_exp/nvidia/model.py:ro"
  )
fi

if [[ -n "$AMP_PORT" ]]; then
  COMMON_MOUNTS+=(
    -v "$AMP_PORT/hcfuse/hyperconnection.py:$VLLM_PKG/models/qwen4_exp/nvidia/hyperconnection.py:ro"
    -v "$AMP_PORT/skinny86/skinny86.py:/skinny86/skinny86.py:ro"
    -v "$AMP_PORT/skinny86/plans_sm86.json:/skinny86/plans_sm86.json:ro"
    -v "$AMP_PORT/skinny86/plans_w8_sm86.json:/skinny86/plans_w8_sm86.json:ro"
    -v "$AMP_PORT/skinny86/w8_gemm.py:/skinny86/w8_gemm.py:ro"
    -v "$AMP_PORT/draftw8/qwen3_dflash2.py:$VLLM_PKG/model_executor/models/qwen3_dflash2.py:ro"
    -v "$AMP_PORT/draftw8/w8_gemm.py:/draftw8/w8_gemm.py:ro"
    -v "$AMP_PORT/draftw8/draft_vocab.py:/draftw8/draft_vocab.py:ro"
    -v "$AMP_PORT/draftw8/draft_vocab_order.npy:/draftw8/draft_vocab_order.npy:ro"
    -v "$AMP_PORT/draftw8/draft_vocab_order_special.txt:/draftw8/draft_vocab_order_special.txt:ro"
    -v "$AMP_PORT/moefast/moefast.py:/moefast/moefast.py:ro"
    -v "$AMP_PORT/moefast/moe_runner.py:$VLLM_PKG/model_executor/layers/fused_moe/runner/moe_runner.py:ro"
    -v "$AMP_PORT/moefast/marlin_moe.py:$VLLM_PKG/model_executor/layers/fused_moe/experts/marlin_moe.py:ro"
  )
fi

COMMON_ENV=(
  -e "QWEN4_ENGRAM_SHM_FILE=/dev/shm/qwen4_engram_uva_v1.bin"
  -e "VLLM_SSM_CONV_STATE_LAYOUT=DS"
  -e "VLLM_KV_CACHE_LAYOUT=BLNHC"
  -e "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128"
  -e "SEALKV_TRELLIS_BACKEND=cuda"
  -e "SEALKV_GENCODE=-gencode=arch=compute_80,code=sm_80"
  -e "SEALKV_ENC_2BIT_DEFS=-std=c++20"
  -e "TORCH_EXTENSIONS_DIR=/sealkv-build"
  -e "VLLM_USE_BREAKABLE_CUDAGRAPH=1"
  -e "QWEN4_HISPARSE_ACTIVE_TAIL_PAGES=2"
  -e "QWEN4_GDN86=1"
  -e "QWEN4_SKINNY86=1"
  -e "QWEN4_HCFUSE=1"
  -e "QWEN4_W8=gdn,qsa,hc,shared"
  -e "QWEN4_MOEFAST=1"
  -e "QWEN4_MOEFAST_FUSE=0"
  -e "QWEN4_MOEFAST_DETALIGN=0"
  -e "QWEN4_DRAFT_HEAD_W8=1"
  -e "QWEN4_DRAFT_BODY_W8=1"
  -e "QWEN4_DRAFT_VOCAB=/draftw8/draft_vocab_order.npy"
  -e "QWEN4_COMPACT_GREEDY=on"
  -e "QWEN4_SEAL2_COMPACT_CAP=135168"
  -e "QWEN4_DFLASH2_TREE_MODE=1"
  -e "QWEN4_DFLASH2_TREE_TEMP=1.5"
  -e "QWEN4_TARGET_LMHEAD_MARLIN_BITS=8"
  -e "PYTHONPATH=/opt/tree_opt:/seal2-modules:/sealkv-src"
  -e "PYTHONUNBUFFERED=1"
)

MM_LIMIT='{"image":{"width":512,"height":512},"video":{"count":1,"num_frames":16,"width":512,"height":512}}'
MEDIA_IO='{"video":{"num_frames":16}}'

TP2_EXTRA=()
TP1_EXTRA=()
if [[ -n "$AMP_PORT" ]]; then
  TP2_EXTRA+=(-v "$AMP_PORT/w8_shadow_gemm.py:$VLLM_PKG/models/qwen4_exp/nvidia/low_latency_gemm.py:ro")
  TP1_EXTRA+=(-v "$AMP_PORT/skinny86/low_latency_gemm.py:$VLLM_PKG/models/qwen4_exp/nvidia/low_latency_gemm.py:ro")
fi

$DOCKER_BIN run -d --pull never --name qwen4-swarm-tp2 --ipc=host --network=host \
  --gpus "device=${TP2_GPUS}" \
  "${COMMON_ENV[@]}" \
  -e "QWEN4_SEAL2_HEADS=1" \
  -e "VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1" \
  -e "QWEN4_FLASHINFER_PCIE_IPC=1" \
  -e "NCCL_P2P_LEVEL=SYS" \
  -v "$CACHE_ROOT/tp2-triton:/qwen4-triton-cache:rw" \
  "${TP2_EXTRA[@]}" "${COMMON_MOUNTS[@]}" \
  "$VLLM_IMAGE" \
  /checkpoint --tokenizer /tokenizer --trust-remote-code \
  --host 127.0.0.1 --port "$TP2_PORT" --served-model-name "$SERVED_MODEL" \
  --tensor-parallel-size 2 --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --limit-mm-per-prompt "$MM_LIMIT" --media-io-kwargs "$MEDIA_IO" \
  --block-size 2304 --max-model-len 1048576 \
  --max-num-seqs 14 --max-num-batched-tokens 3072 \
  --long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive \
  --prefill-schedule-interval 2 --watermark 0.08 \
  --gpu-memory-utilization 0.97 --kv-cache-memory-bytes "$TP2_KV_BYTES" \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --attention-config.hisparse_config '{"eager_host_mirror":false}' \
  --engram-config '{"cpu_offload":true,"disk_offload":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method":"dflash","model":"/drafter","num_speculative_tokens":7,"rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16"}' \
  --disable-custom-all-reduce --enable-prefix-caching --disable-flashinfer-autotune --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$TP2_HOST_GIB,\"experimental_qwen4_seal2_hisparse\":true}}" \
  >/dev/null

wait_ready qwen4-swarm-tp2 "$TP2_PORT" 420

$DOCKER_BIN run -d --pull never --name qwen4-swarm-gpu1 --ipc=host --network=host \
  --gpus "device=${TP1_GPU}" \
  "${COMMON_ENV[@]}" \
  -e "QWEN4_SEAL2_HEADS=2" \
  -v "$CACHE_ROOT/tp1-triton:/qwen4-triton-cache:rw" \
  "${TP1_EXTRA[@]}" "${COMMON_MOUNTS[@]}" \
  "$VLLM_IMAGE" \
  /checkpoint --tokenizer /tokenizer --trust-remote-code \
  --host 127.0.0.1 --port "$TP1_PORT" --served-model-name "$SERVED_MODEL" \
  --tensor-parallel-size 1 --pipeline-parallel-size 1 --distributed-executor-backend mp \
  --limit-mm-per-prompt "$MM_LIMIT" --media-io-kwargs "$MEDIA_IO" \
  --block-size 2304 --max-model-len 1048576 \
  --max-num-seqs 6 --max-num-batched-tokens 2048 \
  --long-prefill-token-threshold 2048 --long-prefill-token-threshold-adaptive \
  --prefill-schedule-interval 2 --watermark 0.08 \
  --gpu-memory-utilization 0.97 --kv-cache-memory-bytes "$TP1_KV_BYTES" \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --attention-config.hisparse_config '{"eager_host_mirror":false}' \
  --engram-config '{"cpu_offload":true,"disk_offload":false}' \
  --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
  --speculative-config '{"method":"dflash","model":"/drafter","num_speculative_tokens":7,"rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16"}' \
  --disable-custom-all-reduce --enable-prefix-caching --disable-flashinfer-autotune --enable-prompt-tokens-details \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$TP1_HOST_GIB,\"experimental_qwen4_seal2_hisparse\":true}}" \
  >/dev/null

wait_ready qwen4-swarm-gpu1 "$TP1_PORT" 360
show_status
