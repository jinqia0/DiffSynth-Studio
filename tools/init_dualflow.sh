#!/bin/bash
# Quick script to initialize dual-flow model from standard checkpoint

# Configuration
SOURCE_CHECKPOINT="models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors"
OUTPUT_CHECKPOINT="models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors"

# Architecture configuration
FIRST_BRANCH_BLOCKS=10
SHARED_BLOCKS=10
SECOND_BRANCH_BLOCKS=10

echo "=========================================="
echo "Dual-Flow Model Initialization"
echo "=========================================="
echo "Source: $SOURCE_CHECKPOINT"
echo "Output: $OUTPUT_CHECKPOINT"
echo "Architecture: ${FIRST_BRANCH_BLOCKS}+${SHARED_BLOCKS}+${SECOND_BRANCH_BLOCKS} blocks"
echo "=========================================="
echo ""

# Check if source exists
if [ ! -f "$SOURCE_CHECKPOINT" ]; then
    echo "Error: Source checkpoint not found at $SOURCE_CHECKPOINT"
    echo "Please update SOURCE_CHECKPOINT in this script to point to your checkpoint."
    exit 1
fi

# Run initialization
python tools/init_dualflow_from_standard_dit.py \
    --source_checkpoint "$SOURCE_CHECKPOINT" \
    --output_checkpoint "$OUTPUT_CHECKPOINT" \
    --first_branch_blocks $FIRST_BRANCH_BLOCKS \
    --shared_blocks $SHARED_BLOCKS \
    --second_branch_blocks $SECOND_BRANCH_BLOCKS

if [ $? -eq 0 ]; then
    echo ""
    echo "=========================================="
    echo "✓ Initialization successful!"
    echo "=========================================="
    echo "Checkpoint saved to: $OUTPUT_CHECKPOINT"
    echo ""
    echo "Next steps:"
    echo "  1. Load the checkpoint in your training/inference code"
    echo "  2. Use WanMaskModelDualFlow class"
    echo "  3. Fine-tune for your video-mask generation task"
    echo "=========================================="
else
    echo ""
    echo "=========================================="
    echo "✗ Initialization failed"
    echo "=========================================="
    echo "Please check the error messages above."
    exit 1
fi
