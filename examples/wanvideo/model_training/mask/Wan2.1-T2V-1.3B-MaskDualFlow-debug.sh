cd /home/hadoop-mtaigc-live/mhi/DiffSynth-Studio

export PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/envs/miniconda3/envs/diffsynth/bin:$PATH"

# ============================================================================
# Configuration
# ============================================================================

OUTPUT_DIR="./models/train/Wan2.1-T2V-1.3B-MaskDualFlow_lora_debug_0.1_2"
OUTPUT_DIR="${OUTPUT_DIR}/$(date +'%Y%m%d_%H%M%S')"
mkdir -p $OUTPUT_DIR

LOG_FILE="${OUTPUT_DIR}/train.log"

ACCELERATE_CONFIG="examples/wanvideo/model_training/full/accelerate_config_14B.yaml"

accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path "" \
  --dataset_metadata_path data/dataset_mask/metadata.csv \
  --data_file_keys "video,input_mask" \
  --extra_inputs "input_mask" \
  --height 480 \
  --width 832 \
  --num_frames 81 \
  --dataset_repeat 1 \
  --dataset_num_workers 4 \
  --model_paths '[
      "/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/WanMask/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors",
      "/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/wan_t2v_mask/ckpts/Wan2.1-T2V-MASK-1.3B/Wan2.1_VAE.pth",
      "/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/wan_t2v_mask/ckpts/Wan2.1-T2V-MASK-1.3B/models_t5_umt5-xxl-enc-bf16.pth"
    ]' \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --trainable_models "dit" \
  --lora_base_model "dit" \
  --lora_target_modules ".*(first|second)_mask_branch.*\.(q|k|v|o|ffn\.(0|2))" \
  --lora_checkpoint /home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskDualFlow_lora-latent-0.1/20260302_165928/step-3000.safetensors \
  --lora_rank 32 \
  --task "debug:dual" \
  --special_mode "dualflow" \
  --save_steps 500 \
  --output_path $OUTPUT_DIR \
  --use_gradient_checkpointing 2>&1 | tee -a $LOG_FILE
