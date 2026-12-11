#!/usr/bin/env bash
# myQwen4Serve — 3-GPU Symmetric DP3 Launcher (3x TP1, Zero PCIe AllReduce)
#
# Highlights:
#   - 3 independent SM80 replicas (ports 18150, 18151, 18152)
#   - FULL-CUDA-Graph Optimal N-Node Tree Verification (N=7) over DFlash2
#   - Seal2 2-bit Packed HiSparse KV (12.4 GiB/GPU -> 12.45x 1M-token capacity across 3 GPUs)
#   - SM80 Software FP8 QSA Indexer + Shared /dev/shm UVA Engram (19.4 GiB shared across all 3 GPUs)
#   - Staggered weight loading to keep peak host RAM clean (0 swap, >=12 GiB RAM free on 91 GiB host)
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
AMP_PORT="${AMP_PORT:-}"       # Optional Ampere W8/Skinny86/MoEFast/DraftW8 port dir
DFLASH_OV="${DFLASH_OV:-}"     # Optional DFlash2 model config overlay dir

GPU_IDS=(${GPU_IDS:-0 1 2})
PORTS=(${PORTS:-18150 18151 18152})
HOST_GIB="${HOST_GIB:-12.4}"
KV_BYTES="${KV_BYTES:-7516192768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-2048}"
LONG_PREFILL_THRESH="${LONG_PREFILL_THRESH:-2048}"
TREE_TEMP="${TREE_TEMP:-1.5}"
SERVED_MODEL="${SERVED_MODEL:-qwen4-35b-a3b}"
CACHE_ROOT="${CACHE_ROOT:-$REPO_ROOT/.cache}"
VLLM_PKG="/usr/local/lib/python3.14/dist-packages/vllm"

ACTION="${1:-status}"

stop_all() {
  echo "[dp3] Stopping myQwen4Serve containers..."
  $DOCKER_BIN rm -f qwen4-dp3-gpu0 qwen4-dp3-gpu1 qwen4-dp3-gpu2 qwen4-swarm-tp2 qwen4-swarm-gpu1 >/dev/null 2>&1 || true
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
      echo "[dp3] $name (:$port) READY in ${elapsed}s"
      return 0
    fi
    if ! $DOCKER_BIN ps --filter "name=^/${name}$" --format "{{.Names}}" | grep -qx "$name"; then
      echo "[dp3] ERROR: $name exited early!" >&2
      $DOCKER_BIN logs --tail 60 "$name" 2>&1 >&2 || true
      return 1
    fi
    sleep 3
    elapsed=$((elapsed + 3))
  done
  echo "[dp3] ERROR: $name (:$port) timed out after ${timeout}s" >&2
  return 1
}

case "$ACTION" in
  stop)   stop_all; show_status; exit 0 ;;
  status) show_status; exit 0 ;;
  start)  ;;
  *)      echo "Usage: $0 {start|stop|status}" >&2; exit 2 ;;
esac

if [[ ! -f "$REPO_ROOT/kernels/tree_pkg/tree_selector.so" || ! -f "$REPO_ROOT/kernels/tree_pkg/tree_gdn_mtp.so" ]]; then
  echo "ERROR: Build SM80 CUDA extensions first via kernels/build_kernels.sh" >&2
  exit 1
fi

stop_all
mkdir -p "$SEALKV_BUILD" "$CACHE_ROOT/triton-0" "$CACHE_ROOT/triton-1" "$CACHE_ROOT/triton-2"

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
    -v "$AMP_PORT/skinny86/low_latency_gemm.py:$VLLM_PKG/models/qwen4_exp/nvidia/low_latency_gemm.py:ro"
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
  -e "QWEN4_SEAL2_HEADS=2"
  -e "QWEN4_SEAL2_COMPACT_CAP=135168"
  -e "QWEN4_DFLASH2_TREE_MODE=1"
  -e "QWEN4_DFLASH2_TREE_TEMP=$TREE_TEMP"
  -e "QWEN4_TARGET_LMHEAD_MARLIN_BITS=8"
  -e "PYTHONPATH=/opt/tree_opt:/seal2-modules:/sealkv-src"
  -e "PYTHONUNBUFFERED=1"
)

MM_LIMIT='{"image":{"width":512,"height":512},"video":{"count":1,"num_frames":16,"width":512,"height":512}}'
MEDIA_IO='{"video":{"num_frames":16}}'

for idx in 0 1 2; do
  name="qwen4-dp3-gpu${idx}"
  gpu="${GPU_IDS[$idx]}"
  port="${PORTS[$idx]}"
  echo "[dp3] Launching $name on GPU $gpu (:$port, Seal2 host=${HOST_GIB} GiB)..."
  $DOCKER_BIN run -d --pull never --name "$name" --ipc=host --network=host \
    --gpus "device=${gpu}" \
    "${COMMON_ENV[@]}" \
    -v "$CACHE_ROOT/triton-${idx}:/qwen4-triton-cache:rw" \
    "${COMMON_MOUNTS[@]}" \
    "$VLLM_IMAGE" \
    /checkpoint --tokenizer /tokenizer --trust-remote-code \
    --host 127.0.0.1 --port "$port" \
    --served-model-name "$SERVED_MODEL" \
    --tensor-parallel-size 1 --pipeline-parallel-size 1 --distributed-executor-backend mp \
    --limit-mm-per-prompt "$MM_LIMIT" --media-io-kwargs "$MEDIA_IO" \
    --block-size 2304 --max-model-len 1048576 \
    --max-num-seqs "$MAX_NUM_SEQS" --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
    --long-prefill-token-threshold "$LONG_PREFILL_THRESH" --long-prefill-token-threshold-adaptive \
    --prefill-schedule-interval 2 --watermark 0.08 \
    --gpu-memory-utilization 0.97 --kv-cache-memory-bytes "$KV_BYTES" \
    --dtype bfloat16 --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --attention-config.hisparse_config '{"eager_host_mirror":false}' \
    --engram-config '{"cpu_offload":true,"disk_offload":false}' \
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}' \
    --speculative-config '{"method":"dflash","model":"/drafter","num_speculative_tokens":7,"rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16"}' \
    --disable-custom-all-reduce --enable-prefix-caching --disable-flashinfer-autotune --enable-prompt-tokens-details \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
    --kv-transfer-config "{\"kv_connector\":\"HiSparseConnector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"host_pool_gib\":$HOST_GIB,\"experimental_qwen4_seal2_hisparse\":true}}" \
    >/dev/null

  for _w in $(seq 1 30); do
    if $DOCKER_BIN logs "$name" 2>&1 | grep -q "Model loading took"; then
      echo "[dp3]   $name weights loaded, starting next replica..."
      break
    fi
    sleep 3
  done
done

for idx in 0 1 2; do
  wait_ready "qwen4-dp3-gpu${idx}" "${PORTS[$idx]}" 480
done

show_status
