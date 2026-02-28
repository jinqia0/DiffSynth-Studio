#!/usr/bin/env python3
"""
Initialize WanMaskModelDualFlow from standard 30-block WanModel checkpoint.

This script loads a standard Wan2.1-T2V-1.3B checkpoint and initializes a dual-flow
mask model by:
1. Reusing video branch blocks directly from the source model
2. Copying parameters to mask branch blocks (separate learnable copies)
3. Preserving all other model components (embeddings, head, etc.)

Usage:
    python tools/init_dualflow_from_standard_dit.py \
        --source_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \
        --output_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors
"""

import torch
import argparse
from pathlib import Path
from safetensors.torch import load_file, save_file
from collections import OrderedDict


def parse_args():
    parser = argparse.ArgumentParser(description="Initialize dual-flow model from standard DiT")
    parser.add_argument(
        "--source_checkpoint",
        type=str,
        default="models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors",
        help="Path to source checkpoint (standard 30-block WanModel)"
    )
    parser.add_argument(
        "--output_checkpoint",
        type=str,
        default="models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors",
        help="Path to output checkpoint (dual-flow model)"
    )
    parser.add_argument(
        "--first_branch_blocks",
        type=int,
        default=10,
        help="Number of blocks in first branch"
    )
    parser.add_argument(
        "--shared_blocks",
        type=int,
        default=10,
        help="Number of shared blocks"
    )
    parser.add_argument(
        "--second_branch_blocks",
        type=int,
        default=10,
        help="Number of blocks in second branch"
    )
    return parser.parse_args()


def map_standard_to_dualflow(
    source_state_dict: dict,
    first_branch_blocks: int = 10,
    shared_blocks: int = 10,
    second_branch_blocks: int = 10
) -> dict:
    """
    Map standard 30-block DiT state dict to dual-flow architecture.

    Architecture mapping:
        Standard blocks[0:30] -> Dual-flow structure:
        - blocks[0:10]   -> first_video_branch[0:10] (reuse)
        - blocks[0:10]   -> first_mask_branch[0:10] (copy)
        - blocks[10:20]  -> shared_blocks[0:10] (reuse)
        - blocks[20:30]  -> second_video_branch[0:10] (reuse)
        - blocks[20:30]  -> second_mask_branch[0:10] (copy)

    Args:
        source_state_dict: State dict from standard WanModel
        first_branch_blocks: Number of blocks in first branch
        shared_blocks: Number of shared blocks
        second_branch_blocks: Number of blocks in second branch

    Returns:
        New state dict for WanMaskModelDualFlow
    """
    total_blocks = first_branch_blocks + shared_blocks + second_branch_blocks
    assert total_blocks == 30, f"Total blocks must be 30, got {total_blocks}"

    new_state_dict = OrderedDict()

    # Track block indices
    first_end = first_branch_blocks
    shared_end = first_end + shared_blocks
    second_end = shared_end + second_branch_blocks

    print(f"\n{'='*80}")
    print(f"Mapping standard 30-block DiT to dual-flow architecture")
    print(f"{'='*80}")
    print(f"First branch blocks: {first_branch_blocks} (0-{first_end-1})")
    print(f"Shared blocks: {shared_blocks} ({first_end}-{shared_end-1})")
    print(f"Second branch blocks: {second_branch_blocks} ({shared_end}-{second_end-1})")
    print(f"{'='*80}\n")

    # Copy all non-block parameters directly
    non_block_keys = []
    block_keys = []

    for key in source_state_dict.keys():
        if key.startswith("blocks."):
            block_keys.append(key)
        else:
            new_state_dict[key] = source_state_dict[key].clone()
            non_block_keys.append(key)

    print(f"✓ Copied {len(non_block_keys)} non-block parameters")
    print(f"  (embeddings, head, time projection, etc.)\n")

    # Process blocks
    video_branch_count = 0
    mask_branch_count = 0
    shared_count = 0

    for key in sorted(block_keys):
        # Extract block index: "blocks.X.layer.weight" -> X
        parts = key.split(".")
        block_idx = int(parts[1])
        suffix = ".".join(parts[2:])  # Everything after "blocks.X"

        # Map to dual-flow architecture
        if block_idx < first_end:
            # First branch: blocks[0:10]
            local_idx = block_idx
            # Video branch: reuse
            video_key = f"first_video_branch.{local_idx}.{suffix}"
            new_state_dict[video_key] = source_state_dict[key]
            # Mask branch: copy
            mask_key = f"first_mask_branch.{local_idx}.{suffix}"
            new_state_dict[mask_key] = source_state_dict[key].clone()
            video_branch_count += 1
            mask_branch_count += 1

        elif block_idx < shared_end:
            # Shared blocks: blocks[10:20]
            local_idx = block_idx - first_end
            shared_key = f"shared_blocks.{local_idx}.{suffix}"
            new_state_dict[shared_key] = source_state_dict[key]
            shared_count += 1

        else:
            # Second branch: blocks[20:30]
            local_idx = block_idx - shared_end
            # Video branch: reuse
            video_key = f"second_video_branch.{local_idx}.{suffix}"
            new_state_dict[video_key] = source_state_dict[key]
            # Mask branch: copy
            mask_key = f"second_mask_branch.{local_idx}.{suffix}"
            new_state_dict[mask_key] = source_state_dict[key].clone()
            video_branch_count += 1
            mask_branch_count += 1

    print(f"✓ Mapped blocks:")
    print(f"  - Video branches: {video_branch_count} parameters")
    print(f"  - Mask branches: {mask_branch_count} parameters (copied)")
    print(f"  - Shared blocks: {shared_count} parameters")
    print(f"  - Total new parameters: {len(new_state_dict)}")
    print(f"  - Original parameters: {len(source_state_dict)}")

    # Verify all keys are mapped
    expected_video_params = (first_branch_blocks + second_branch_blocks) * len([k for k in block_keys if k.startswith("blocks.0.")])
    expected_mask_params = expected_video_params
    expected_shared_params = shared_blocks * len([k for k in block_keys if k.startswith("blocks.0.")])

    print(f"\n{'='*80}")
    print(f"Initialization complete!")
    print(f"{'='*80}\n")

    return new_state_dict


def verify_model_compatibility(state_dict: dict):
    """Verify that the source checkpoint is compatible (30 blocks expected)."""
    block_indices = set()
    for key in state_dict.keys():
        if key.startswith("blocks."):
            block_idx = int(key.split(".")[1])
            block_indices.add(block_idx)

    num_blocks = len(block_indices)
    if num_blocks != 30:
        raise ValueError(
            f"Expected 30 blocks in source checkpoint, found {num_blocks}. "
            f"This script is designed for Wan2.1-T2V-1.3B (30-block) models."
        )

    print(f"✓ Source checkpoint verified: {num_blocks} blocks found")
    return True


def main():
    args = parse_args()

    source_path = Path(args.source_checkpoint)
    output_path = Path(args.output_checkpoint)

    # Validate paths
    if not source_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {source_path}")

    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"Dual-Flow Model Initialization")
    print(f"{'='*80}")
    print(f"Source: {source_path}")
    print(f"Output: {output_path}")
    print(f"{'='*80}\n")

    # Load source checkpoint
    print("Loading source checkpoint...")
    source_state_dict = load_file(str(source_path))
    print(f"✓ Loaded {len(source_state_dict)} parameters\n")

    # Verify compatibility
    verify_model_compatibility(source_state_dict)
    print()

    # Map to dual-flow architecture
    new_state_dict = map_standard_to_dualflow(
        source_state_dict,
        first_branch_blocks=args.first_branch_blocks,
        shared_blocks=args.shared_blocks,
        second_branch_blocks=args.second_branch_blocks
    )

    # Save new checkpoint
    print(f"\nSaving dual-flow checkpoint to: {output_path}")
    save_file(new_state_dict, str(output_path))

    # Verify saved file
    output_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Checkpoint saved successfully ({output_size_mb:.2f} MB)")

    # Print summary
    print(f"\n{'='*80}")
    print(f"Summary")
    print(f"{'='*80}")
    print(f"Architecture: WanMaskModelDualFlow")
    print(f"  - First branch: {args.first_branch_blocks} blocks")
    print(f"  - Shared blocks: {args.shared_blocks} blocks")
    print(f"  - Second branch: {args.second_branch_blocks} blocks")
    print(f"  - Total: {args.first_branch_blocks + args.shared_blocks + args.second_branch_blocks} blocks per stream")
    print(f"\nVideo branch: Reuses weights from source model")
    print(f"Mask branch: Independent copy of weights (trainable)")
    print(f"\nNext steps:")
    print(f"  1. Update model config to use WanMaskModelDualFlow class")
    print(f"  2. Load checkpoint in training/inference pipeline")
    print(f"  3. Fine-tune mask branch for your task")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
