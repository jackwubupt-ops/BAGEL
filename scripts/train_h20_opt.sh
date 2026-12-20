#!/usr/bin/env bash
# Launch script for BAGEL GPU performance optimization & profiling on 8xH20
#
# Environment toggles:
#   ASYNC_OP_OPTIM=1  -> Non-blocking H2D/D2H transfers, pinned memory, async metric all_reduce,
#                        direct GPU TimestepEmbedder arange, eliminate nonzero D2H sync in MSE loss
#   FUSEDOP_OPTIM=1   -> Apex FusedLayerNorm (SigLIP) + Apex FusedRMSNorm & TE FusedRoPE (Qwen2)
#                        + FusedAdamW optimizer (TE / Apex / PyTorch fused fallback)
#   ENABLE_PROFILER=1 -> Run train/pretrain_unified_navit_prof.py and export Chrome traces to TRACE_DIR

set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

export BAGEL_DATA_ROOT="${BAGEL_DATA_ROOT:-./data_example/bagel_example}"
export ASYNC_OP_OPTIM="${ASYNC_OP_OPTIM:-1}"
export FUSEDOP_OPTIM="${FUSEDOP_OPTIM:-0}"
export ENABLE_PROFILER="${ENABLE_PROFILER:-0}"
export TRACE_DIR="${TRACE_DIR:-./trace}"

NUM_NODES="${NUM_NODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-8}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

MODEL_PATH="${MODEL_PATH:-./checkpoints/BAGEL-7B-MoT}"
RUN_NAME="h20_a${ASYNC_OP_OPTIM}_f${FUSEDOP_OPTIM}"
OUTPUT_PATH="${OUTPUT_PATH:-./results/$RUN_NAME}"
CKPT_PATH="${CKPT_PATH:-./checkpoints/$RUN_NAME}"

ENTRY_SCRIPT="train/pretrain_unified_navit.py"
if [[ "${ENABLE_PROFILER}" == "1" ]]; then
  ENTRY_SCRIPT="train/pretrain_unified_navit_prof.py"
  TOTAL_STEPS="${TOTAL_STEPS:-6}"
fi

echo "[BAGEL H20 Launch] script=${ENTRY_SCRIPT} ASYNC_OP_OPTIM=${ASYNC_OP_OPTIM} FUSEDOP_OPTIM=${FUSEDOP_OPTIM}"

torchrun \
  --nnodes="${NUM_NODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${ENTRY_SCRIPT}" \
  --dataset_config_file ./data/configs/example.yaml \
  --model_path "${MODEL_PATH}" \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume_from "${MODEL_PATH}" \
  --finetune_from_hf True \
  --total_steps "${TOTAL_STEPS:-500000}" \
  --wandb_offline "${WANDB_OFFLINE:-True}" \
  --auto_resume "${AUTO_RESUME:-False}" \
  --resume_model_only True \
  --finetune_from_ema True \
  --log_every 1 \
  --lr 2e-5 \
  --num_workers 1 \
  --expected_num_tokens 10240 \
  --max_num_tokens 11520 \
  --max_num_tokens_per_sample 10240 \
  --results_dir "${OUTPUT_PATH}" \
  --checkpoint_dir "${CKPT_PATH}"
