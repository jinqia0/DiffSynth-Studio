#!/bin/bash

# Multi-GPU Batch Inference for Wan2.1-T2V
# Shell script handles GPU assignment and process management
# Python script handles single-GPU inference

# Default values
PROMPTS_PATH="prompts.txt"
OUTPUT_DIR="output_multi_gpu"
MODEL_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/Wan-AI/Wan2.1-T2V-1.3B"
LORA_PATH="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B_lora_100k_1e4/20260309_195345/step-9000.safetensors"
LORA_RANK=32
LORA_SCALE=1.0
NUM_GPUS=""  # Empty means use all available GPUs
MAX_PROMPTS="100"  # Empty means process all prompts
HEIGHT=480
WIDTH=832
NUM_FRAMES=81
NUM_INFERENCE_STEPS=50
CFG_SCALE=5.0
GLOBAL_SEED=42
FPS=15
QUALITY=5
VERBOSE=""
NO_TILED=""

# Parse command line arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --prompts_path)
            PROMPTS_PATH="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --model_path)
            MODEL_PATH="$2"
            shift 2
            ;;
        --lora_path)
            LORA_PATH="$2"
            shift 2
            ;;
        --lora_rank)
            LORA_RANK="$2"
            shift 2
            ;;
        --lora_scale)
            LORA_SCALE="$2"
            shift 2
            ;;
        --num_gpus)
            NUM_GPUS="$2"
            shift 2
            ;;
        --max_prompts)
            MAX_PROMPTS="$2"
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
            GLOBAL_SEED="$2"
            shift 2
            ;;
        --fps)
            FPS="$2"
            shift 2
            ;;
        --quality)
            QUALITY="$2"
            shift 2
            ;;
        --verbose)
            VERBOSE="--verbose"
            shift
            ;;
        --no_tiled)
            NO_TILED="--no_tiled"
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --prompts_path PATH        Path to text file with prompts (default: prompts.txt)"
            echo "  --output_dir DIR          Output directory (default: output_multi_gpu)"
            echo "  --model_path PATH         Path to local model directory"
            echo "  --lora_path PATH          Path to LoRA checkpoint file"
            echo "  --lora_rank N            LoRA rank (default: 32)"
            echo "  --lora_scale N           LoRA scale factor (default: 1.0)"
            echo "  --num_gpus N              Number of GPUs to use (default: all available)"
            echo "  --max_prompts N           Maximum number of prompts to process (default: all)"
            echo "  --height N                Video height (default: 480)"
            echo "  --width N                 Video width (default: 832)"
            echo "  --num_frames N            Number of frames (default: 81)"
            echo "  --num_inference_steps N   Number of inference steps (default: 50)"
            echo "  --cfg_scale N             CFG scale (default: 5.0)"
            echo "  --seed N                  Global random seed (default: 42)"
            echo "  --fps N                   Output video FPS (default: 15)"
            echo "  --quality N               Video quality 1-10 (default: 5)"
            echo "  --verbose                 Enable verbose output"
            echo "  --no_tiled                Disable tiled VAE"
            echo "  -h, --help                Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Run with default settings (all available GPUs, max 100 prompts)"
            echo "  $0"
            echo ""
            echo "  # Use specific number of GPUs"
            echo "  $0 --num_gpus 4"
            echo ""
            echo "  # Process first 10 prompts on 2 GPUs"
            echo "  $0 --max_prompts 10 --num_gpus 2"
            echo ""
            echo "  # Use custom prompts file"
            echo "  $0 --prompts_path ./my_prompts.txt --num_gpus 4"
            echo ""
            echo "  # Without LoRA"
            echo "  $0 --lora_path \"\""
            exit 0
            ;;
        *)
            echo "Unknown option: $1"
            echo "Use -h or --help for usage information"
            exit 1
            ;;
    esac
done

# Function to count valid prompts in the file
count_valid_prompts() {
    local file=$1
    local max_prompts=$2
    local count=0

    while IFS= read -r line || [[ -n "$line" ]]; do
        # Trim whitespace using bash parameter expansion (safer than xargs)
        prompt="${line#"${line%%[![:space:]]*}"}"
        prompt="${prompt%"${prompt##*[![:space:]]}"}"

        # Skip empty lines and comments
        if [[ -n "$prompt" && ! "$prompt" == \#* ]]; then
            ((count++))
            if [[ -n "$max_prompts" && $count -ge $max_prompts ]]; then
                break
            fi
        fi
    done < "$file"
    echo $count
}

# Count total prompts
TOTAL_PROMPTS=$(count_valid_prompts "$PROMPTS_PATH" "$MAX_PROMPTS")

echo "============================================================"
echo "Multi-GPU Batch Inference for Wan2.1-T2V"
echo "============================================================"
echo "Prompts file: $PROMPTS_PATH"
echo "Total prompts: $TOTAL_PROMPTS"
echo "Output directory: $OUTPUT_DIR"
echo "============================================================"

# Determine number of GPUs to use
if [[ -z "$NUM_GPUS" ]]; then
    # Get number of available GPUs from nvidia-smi
    NUM_GPUS=$(nvidia-smi --query-gpu=count --format=csv,noheader 2>/dev/null | head -1)
    if [[ -z "$NUM_GPUS" ]]; then
        echo "Error: Could not detect GPUs. Please specify --num_gpus"
        exit 1
    fi
fi

echo "Using $NUM_GPUS GPUs"

# Calculate chunk size for each GPU
CHUNK_SIZE=$(( (TOTAL_PROMPTS + NUM_GPUS - 1) / NUM_GPUS ))

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Function to run inference on a specific GPU
run_gpu() {
    local gpu_id=$1
    local start_line=$2
    local end_line=$3

    # Build command
    local cmd="CUDA_VISIBLE_DEVICES=$gpu_id python multi_gpu_inference.py"
    cmd="$cmd --gpu_id $gpu_id"
    cmd="$cmd --start_line $start_line"
    cmd="$cmd --end_line $end_line"
    cmd="$cmd --prompts_path \"$PROMPTS_PATH\""
    cmd="$cmd --output_dir \"$OUTPUT_DIR\""

    if [[ -n "$MODEL_PATH" ]]; then
        cmd="$cmd --model_path \"$MODEL_PATH\""
    fi

    if [[ -n "$LORA_PATH" ]]; then
        cmd="$cmd --lora_path \"$LORA_PATH\""
        cmd="$cmd --lora_rank $LORA_RANK"
        cmd="$cmd --lora_scale $LORA_SCALE"
    fi

    cmd="$cmd --height $HEIGHT"
    cmd="$cmd --width $WIDTH"
    cmd="$cmd --num_frames $NUM_FRAMES"
    cmd="$cmd --num_inference_steps $NUM_INFERENCE_STEPS"
    cmd="$cmd --cfg_scale $CFG_SCALE"
    cmd="$cmd --global_seed $GLOBAL_SEED"
    cmd="$cmd --fps $FPS"
    cmd="$cmd --quality $QUALITY"
    cmd="$cmd $VERBOSE"
    cmd="$cmd $NO_TILED"

    # Run the command
    eval $cmd

    return $?
}

# Launch GPU processes
echo ""
echo "Starting GPU processes..."
echo "============================================================"

pids=()
gpu_start_line=1

for ((gpu_id = 0; gpu_id < NUM_GPUS; gpu_id++)); do
    start_line=$gpu_start_line
    end_line=$((gpu_start_line + CHUNK_SIZE - 1))

    # Clamp to total prompts
    if [[ $end_line -gt $TOTAL_PROMPTS ]]; then
        end_line=$TOTAL_PROMPTS
    fi

    if [[ $start_line -le $end_line ]]; then
        echo "GPU $gpu_id: Processing lines $start_line to $end_line ($((end_line - start_line + 1)) prompts)"

        # Launch in background
        run_gpu "$gpu_id" "$start_line" "$end_line" &
        pids+=($!)

        # Move to next chunk
        gpu_start_line=$((end_line + 1))
    fi

    # Stop if we've processed all prompts
    if [[ $gpu_start_line -gt $TOTAL_PROMPTS ]]; then
        break
    fi
done

echo "============================================================"
echo ""

# Wait for all processes to complete
echo "Waiting for all processes to complete..."
FAILED=0
SUCCESS=0

for pid in "${pids[@]}"; do
    if wait $pid; then
        ((SUCCESS++))
        echo "[PID $pid] Completed successfully"
    else
        ((FAILED++))
        echo "[PID $pid] Failed with exit code $?"
    fi
done

# Final summary
echo ""
echo "============================================================"
echo "All processes finished!"
echo "============================================================"
echo "Total processes: ${#pids[@]}"
echo "Successful: $SUCCESS"
echo "Failed: $FAILED"
echo "Output directory: $OUTPUT_DIR"
echo "============================================================"

if [[ $FAILED -eq 0 ]]; then
    exit 0
else
    exit 1
fi
