cd /home/hadoop-mtaigc-live/mhi/DiffSynth-Studio

export PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/envs/miniconda3/envs/diffsynth/bin:$PATH"

# ============================================================================
# Configuration
# ============================================================================

OUTPUT_DIR="./models/train/Wan2.1-T2V-1.3B_lora_100k_1e4"
OUTPUT_DIR="${OUTPUT_DIR}/$(date +'%Y%m%d_%H%M%S')"
mkdir -p $OUTPUT_DIR

LOG_FILE="${OUTPUT_DIR}/train.log"

# ACCELERATE_CONFIG="examples/wanvideo/model_training/full/accelerate_config_14B.yaml"

accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path "" \
  --dataset_metadata_path data/mhi_fine/metadata_100k.csv \
  --dataset_num_workers 4 \
  --height 480 \
  --width 832 \
  --dataset_repeat 1 \
  --model_id_with_origin_paths "Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors,Wan-AI/Wan2.1-T2V-1.3B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-1.3B:Wan2.1_VAE.pth" \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --remove_prefix_in_ckpt "pipe.dit." \
  --lora_base_model "dit" \
  --lora_target_modules "q,k,v,o,ffn.0,ffn.2" \
  --lora_rank 32 \
  --save_steps 500 \
  --output_path $OUTPUT_DIR 2>&1 | tee -a $LOG_FILE
