#!/bin/bash

# Example script for running Wan2.1-T2V-1.3B-MaskDualFlow inference

# Default paths
CHECKPOINT_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskDualFlow_lora-latent-0.1/20260302_165928/step-3000.safetensors"
CSV_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/data/dataset_mask/metadata.csv"

# Example 1: Baseline inference (no mask conditioning)
echo "Running baseline inference..."
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --csv_path "$CSV_PATH" \
    --csv_row 0 \
    --num_frames 81 \
    --num_inference_steps 50 \
    --cfg_scale 1.0 \
    --seed 0 \
    --output_prefix "baseline_row0"

# Example 2: With mask latent conditioning (weak strength)
echo "Running with weak mask conditioning..."
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --csv_path "$CSV_PATH" \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 0.1 \
    --num_frames 81 \
    --num_inference_steps 50 \
    --cfg_scale 1.0 \
    --seed 0 \
    --output_prefix "weak_cond_row0"

# Example 3: With mask conditioning and intermediate results saving
echo "Running with mask conditioning and intermediate results..."
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path "$CHECKPOINT_PATH" \
    --csv_path "$CSV_PATH" \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 0.1 \
    --experiment_name "debug_row0_$(date +%Y%m%d_%H%M%S)" \
    --base_intermediate_dir "./intermediate_results" \
    --num_frames 81 \
    --num_inference_steps 50 \
    --cfg_scale 1.0 \
    --seed 0 \
    --output_prefix "debug_row0"

echo "All inference runs completed!"
