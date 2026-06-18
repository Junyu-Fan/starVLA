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
# === Please modify the following paths according to your environment ===
Framework_name=QwenPI_v3
# freeze_module_list='qwen_vl_interface'
freeze_module_list=''
base_vlm=/data6/fjy/starVLA/playground/Pretrained_models/Qwen3.5-0.8B
# Leave this empty when starting from the Qwen3.5 VLM. A checkpoint from another
# VLM size or architecture is not shape-compatible with this action model.
pretrained_checkpoint=${PRETRAINED_CHECKPOINT:-}
config_yaml=examples/LIBERO/train_files/starvla_qwen35_08b_pi_v3_libero_spatial.yaml
# libero_data_root=/data6/fjy/starVLA/playground/Datasets/LEROBOT_LIBERO_DATA
libero_data_root=/data6/fjy/UniModVLA/datasets/starvla_256px_smoke_root
data_mix=libero_spatial
run_root_dir=./results/Checkpoints
run_id=${RUN_ID:-qwen35_08b_pi_v3_spatial_256px_30k_effbs6_nofreeze}


max_train_steps=${MAX_TRAIN_STEPS:-30000}
save_interval=${SAVE_INTERVAL:-3000}
logging_frequency=10
eval_interval=100
num_processes=${NUM_PROCESSES:-1}
deepspeed_config=starVLA/config/deepseeds/deepspeed_zero2.yaml
# === End of environment variable configuration ===
###########################################################################################

# Disable online logging by default; set WANDB_MODE=online to enable it.
export WANDB_MODE="${WANDB_MODE:-disabled}"

output_dir=${run_root_dir}/${run_id}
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
  --main_process_port 29501 \
  starVLA/training/train_starvla.py \
  --config_yaml "${config_yaml}" \
  --framework.name "${Framework_name}" \
  --framework.qwenvl.base_vlm "${base_vlm}" \
  "${pretrained_checkpoint_args[@]}" \
  --datasets.vla_data.data_root_dir "${libero_data_root}" \
  --datasets.vla_data.data_mix "${data_mix}" \
  --datasets.vla_data.per_device_batch_size 1 \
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
