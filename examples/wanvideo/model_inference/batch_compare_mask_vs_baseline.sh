#!/bin/bash
# Batch comparison script: Mask Modulation vs Baseline
# Generates videos for 20 samples from metadata.csv

# Set environment
cd "$(dirname "$0")"
cd ../..

# Paths
PYTHON_SCRIPT="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.py"
CSV_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/data/dataset_mask/metadata.csv"
FULL_MASK_MODEL_PATH="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskModulation_lora/full-step-1500.safetensors"
BASE_MODEL_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/Wan-AI/Wan2.1-T2V-1.3B"
OUTPUT_DIR="output_comparison"

# Default parameters
NUM_SAMPLES=20
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_INFERENCE_STEPS=50
CFG_SCALE=5.0
SEED=0
DEVICE="cuda"

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --num_samples)
            NUM_SAMPLES="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --full_mask_model_path)
            FULL_MASK_MODEL_PATH="$2"
            shift 2
            ;;
        --base_model_path)
            BASE_MODEL_PATH="$2"
            shift 2
            ;;
        --height)
            HEIGHT="$2"
            shift 2
            ;;
        --width)
            WIDTH="$2"
            shift 2
            ;;
        --num_frames)
            NUM_FRAMES="$2"
            shift 2
            ;;
        --num_inference_steps)
            NUM_INFERENCE_STEPS="$2"
            shift 2
            ;;
        --cfg_scale)
            CFG_SCALE="$2"
            shift 2
            ;;
        --seed)
            SEED="$2"
            shift 2
            ;;
        --baseline_only)
            BASELINE_ONLY="--baseline_only"
            shift
            ;;
        --mask_only)
            MASK_ONLY="--mask_only"
            shift
            ;;
        --device)
            DEVICE="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            exit 1
            ;;
    esac
done

# Print configuration
echo "=========================================="
echo "Batch Comparison: Mask Modulation vs Baseline"
echo "=========================================="
echo "CSV Path: $CSV_PATH"
echo "Num Samples: $NUM_SAMPLES"
echo "Output Dir: $OUTPUT_DIR"
echo "Checkpoints:"
echo "  - Mask Modulation: $FULL_MASK_MODEL_PATH"
echo "  - Baseline: $BASE_MODEL_PATH"
echo ""
echo "Generation Parameters:"
echo "  - Height: $HEIGHT"
echo "  - Width: $WIDTH"
echo "  - Num Frames: $NUM_FRAMES"
echo "  - Inference Steps: $NUM_INFERENCE_STEPS"
echo "  - CFG Scale: $CFG_SCALE"
echo "  - Seed: $SEED"
echo "  - Device: $DEVICE"
echo "=========================================="
echo ""

# Run the Python script
python $PYTHON_SCRIPT \
    --csv_path "$CSV_PATH" \
    --num_samples $NUM_SAMPLES \
    --full_mask_model_path "$FULL_MASK_MODEL_PATH" \
    --base_model_path "$BASE_MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --height $HEIGHT \
    --width $WIDTH \
    --num_frames $NUM_FRAMES \
    --num_inference_steps $NUM_INFERENCE_STEPS \
    --cfg_scale $CFG_SCALE \
    --seed $SEED \
    --device $DEVICE \
    $BASELINE_ONLY \
    $MASK_ONLY

echo ""
echo "=========================================="
echo "Script completed!"
echo "Output saved to: $OUTPUT_DIR"
echo "=========================================="
