#!/usr/bin/env bash
# Muse Glimmer 1.5 30B (EXL3 3.0bpw) を 12GB × 2 で動かす。設定は環境変数で変える。
set -euo pipefail
cd "$(dirname "$0")"
R=$(cd .. && pwd); X=$PWD
export CUDA_HOME=$R/cuda130/nvidia/cu13 TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-12.0}
export PATH=$CUDA_HOME/bin:$PATH PYTHONPATH=$X/extso:$X/overlay:$X/pkgs
export BONSAI_EXL3=1                                  # EXL3 の読み込みを登録
export BONSAI_WINDOW_BATCH=${BONSAI_WINDOW_BATCH:-1}  # 直近の窓の表を全層まとめて更新
export BONSAI_PARSER_CACHE=${BONSAI_PARSER_CACHE:-1}  # 特別なトークンの正規表現を使い回す(0.35.0 用)
export PRISM_AR_INT8=${PRISM_AR_INT8:-1}              # 長文を読むとき、GPU 間の足し合わせを8bitで送る
# 読む順番: 短い順。誰かが書いている間、長い資料は10回に1回・512トークンずつ
export VLLM_STEP_PREFILL_CAP=${VLLM_STEP_PREFILL_CAP:-512} VLLM_PREFILL_EVERY=${VLLM_PREFILL_EVERY:-10}
export VLLM_SMALL_PROMPT=${VLLM_SMALL_PROMPT:-384} VLLM_SRPT_IDLE=${VLLM_SRPT_IDLE:-1} VLLM_CAP_BACKLOG=${VLLM_CAP_BACKLOG:-60000}
export VLLM_SSD_EMBED_DIR=${VLLM_SSD_EMBED_DIR-$X/embed_ssd}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$HOME/.cache/vllm-glimmer}
# 起動後の慣らし(別の処理で待ち、受付が始まったら流す)。WARMUP=0 で切
[[ ${WARMUP:-1} == 1 ]] && { python3 warmup.py "${PORT:-8000}" > warmup.log 2>&1 & }
exec "$R/venv/bin/vllm" serve "${MODEL:-$X/model}" \
  --served-model-name "${NAME:-glimmer}" --tensor-parallel-size 2 \
  --gpu-memory-utilization "${MEM:-0.55}" --kv-cache-memory-bytes "${KV_BYTES:-1017220301}" \
  --max-model-len "${LEN:-auto}" --max-num-seqs "${SEQS:-4}" --block-size 128 \
  --kv-cache-dtype "${KV:-turboquant_k3v2_oscar}" --kv-cache-dtype-skip-layers sliding_window \
  -cc.cudagraph_capture_sizes="${CAPTURE:-[1,2,4,8]}" --disable-flashinfer-autotune \
  --scheduler-cls bonsai_ext.scheduler.BonsaiScheduler \
  --enable-prompt-embeds --language-model-only \
  --reasoning-parser muse --tool-call-parser muse --enable-auto-tool-choice \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8000}" "$@"
