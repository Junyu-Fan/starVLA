#!/usr/bin/env bash
set -euo pipefail

# used for checkpoint saving during distributed communication
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=10000  # unit: seconds
export NCCL_SOCKET_TIMEOUT_MS=360000
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export TOKENIZERS_PARALLELISM=false

###########################################################################################
# UniModVLA 2026-06-18
# Force-aware QwenPI_v3 smoke/train entry. The original no-force LIBERO script is untouched;
# this one opts into QwenPI_v3_Force + libero_spatial_force + include_force.
###########################################################################################
Framework_name=QwenPI_v3_Force
freeze_module_list="${FREEZE_MODULES:-qwen_vl_interface}"
base_vlm="${BASE_VLM:-/data6/fjy/starVLA/playground/Pretrained_models/Qwen3.5-0.8B}"
pretrained_checkpoint="${PRETRAINED_CHECKPOINT:-}"
config_yaml="${CONFIG_YAML:-examples/LIBERO/train_files/starvla_qwen35_08b_pi_v3_force_libero_spatial.yaml}"
libero_data_root="${LIBERO_DATA_ROOT:-/data6/fjy/UniModVLA/datasets/starvla_256px_smoke_root}"
data_mix="${DATA_MIX:-libero_spatial_force}"
run_root_dir="${RUN_ROOT_DIR:-./results/Checkpoints}"
run_id="${RUN_ID:-qwen35_08b_pi_v3_force_spatial_256px}"

max_train_steps="${MAX_TRAIN_STEPS:-30000}"
save_interval="${SAVE_INTERVAL:-3000}"
logging_frequency="${LOGGING_FREQUENCY:-10}"
eval_interval="${EVAL_INTERVAL:-100}"
num_processes="${NUM_PROCESSES:-1}"
per_device_batch_size="${PER_DEVICE_BATCH_SIZE:-1}"
main_process_port="${MAIN_PROCESS_PORT:-29501}"
deepspeed_config="${DEEPSPEED_CONFIG:-starVLA/config/deepseeds/deepspeed_zero2.yaml}"

# Disable online logging by default; set WANDB_MODE=online to enable it.
export WANDB_MODE="${WANDB_MODE:-disabled}"

output_dir="${run_root_dir}/${run_id}"
mkdir -p "${output_dir}"
cp "$0" "${output_dir}/"

pretrained_checkpoint_args=()
if [[ -n "${pretrained_checkpoint}" ]]; then
  pretrained_checkpoint_args=(
    --trainer.pretrained_checkpoint "${pretrained_checkpoint}"
  )
fi

accelerate launch \
  --config_file "${deepspeed_config}" \
  --num_processes "${num_processes}" \
  --main_process_port "${main_process_port}" \
  starVLA/training/train_starvla.py \
  --config_yaml "${config_yaml}" \
  --framework.name "${Framework_name}" \
  --framework.qwenvl.base_vlm "${base_vlm}" \
  "${pretrained_checkpoint_args[@]}" \
  --datasets.vla_data.data_root_dir "${libero_data_root}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.include_force true \
  --datasets.vla_data.per_device_batch_size "${per_device_batch_size}" \
  --datasets.vla_data.video_backend torchvision_av \
  --trainer.freeze_modules "${freeze_module_list}" \
  --trainer.is_resume false \
  --trainer.max_train_steps "${max_train_steps}" \
  --trainer.save_interval "${save_interval}" \
  --trainer.logging_frequency "${logging_frequency}" \
  --trainer.eval_interval "${eval_interval}" \
  --run_root_dir "${run_root_dir}" \
  --run_id "${run_id}" \
  --wandb_project starVLA_Libero \
  --wandb_entity fjy
