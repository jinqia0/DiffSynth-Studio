#!/usr/bin/env python3
"""
Visualize the parameter mapping from standard DiT to dual-flow architecture.

This script prints a detailed mapping table showing how each block in the
standard 30-block model maps to the dual-flow architecture.

Usage:
    python tools/visualize_dualflow_mapping.py
"""


def print_mapping_table():
    """Print detailed mapping table."""
    print("\n" + "="*100)
    print("Parameter Mapping: Standard WanModel → WanMaskModelDualFlow")
    print("="*100)

    # Configuration
    first_branch = 10
    shared = 10
    second_branch = 10

    print(f"\nArchitecture Configuration:")
    print(f"  First branch blocks:  {first_branch}")
    print(f"  Shared blocks:        {shared}")
    print(f"  Second branch blocks: {second_branch}")
    print(f"  Total blocks:         {first_branch + shared + second_branch}")

    print("\n" + "-"*100)
    print(f"{'Standard Model':<25} | {'Video Branch':<30} | {'Mask Branch':<30} | {'Action':<12}")
    print("-"*100)

    # First branch mapping
    print(f"\n{'FIRST BRANCH (Independent Processing)':<25} |")
    print("-"*100)
    for i in range(first_branch):
        standard_name = f"blocks.{i}.*"
        video_name = f"first_video_branch.{i}.*"
        mask_name = f"first_mask_branch.{i}.*"
        action = "Reuse | Copy"
        print(f"{standard_name:<25} | {video_name:<30} | {mask_name:<30} | {action:<12}")

    # Shared blocks mapping
    print(f"\n{'SHARED BLOCKS (Cross-Modality Interaction)':<25} |")
    print("-"*100)
    for i in range(shared):
        standard_idx = i + first_branch
        standard_name = f"blocks.{standard_idx}.*"
        shared_name = f"shared_blocks.{i}.*"
        note = "(Used by both streams)"
        print(f"{standard_name:<25} | {shared_name:<62} | {'Reuse':<12}")

    # Second branch mapping
    print(f"\n{'SECOND BRANCH (Final Processing)':<25} |")
    print("-"*100)
    for i in range(second_branch):
        standard_idx = i + first_branch + shared
        standard_name = f"blocks.{standard_idx}.*"
        video_name = f"second_video_branch.{i}.*"
        mask_name = f"second_mask_branch.{i}.*"
        action = "Reuse | Copy"
        print(f"{standard_name:<25} | {video_name:<30} | {mask_name:<30} | {action:<12}")

    print("-"*100)

    # Legend
    print("\nAction Legend:")
    print("  Reuse: Parameter tensor is directly reused (same memory)")
    print("  Copy:  Parameter tensor is cloned (independent copy)")
    print("  Reuse | Copy: Left branch reuses, right branch copies")

    # Statistics
    print("\nParameter Statistics:")
    print(f"  Video branch blocks:  {first_branch + second_branch} (reused from standard)")
    print(f"  Mask branch blocks:   {first_branch + second_branch} (independent copies)")
    print(f"  Shared blocks:        {shared} (shared between streams)")
    print(f"  Total unique blocks:  {first_branch + shared + second_branch + (first_branch + second_branch)}")

    # Non-block parameters
    print("\nNon-Block Parameters (Shared by all):")
    non_block_params = [
        "patch_embedding.*",
        "text_embedding.*",
        "time_embedding.*",
        "time_projection.*",
        "head.*",
        "freqs",
    ]
    for param in non_block_params:
        print(f"  - {param:<30} (Reused)")

    print("\n" + "="*100 + "\n")


def print_forward_flow():
    """Print forward pass data flow."""
    print("="*100)
    print("Forward Pass Data Flow")
    print("="*100)

    print("\nVideo Stream:")
    print("  Input (x) → Patchify → Time/Text Embedding")
    print("           ↓")
    print("  First Video Branch (blocks 0-9)")
    print("           ↓")
    print("  Shared Blocks (blocks 10-19) ←→ Cross-modality interaction")
    print("           ↓")
    print("  Second Video Branch (blocks 20-29)")
    print("           ↓")
    print("  Head → Output (video_pred)")

    print("\nMask Stream:")
    print("  Input (mask) → Patchify → Time/Text Embedding")
    print("           ↓")
    print("  First Mask Branch (blocks 0-9)")
    print("           ↓")
    print("  Shared Blocks (blocks 10-19) ←→ Cross-modality interaction")
    print("           ↓")
    print("  Second Mask Branch (blocks 20-29)")
    print("           ↓")
    print("  Head → Output (mask_pred)")

    print("\nKey Points:")
    print("  • Both streams share the same shared_blocks (memory efficient)")
    print("  • Both streams share the same head (same output space)")
    print("  • Embeddings are shared (consistent feature space)")
    print("  • Video/mask branches are independent (specialized processing)")

    print("\n" + "="*100 + "\n")


def print_training_strategies():
    """Print recommended training strategies."""
    print("="*100)
    print("Training Strategies")
    print("="*100)

    strategies = [
        {
            "name": "Strategy 1: Mask Branch Only",
            "description": "Fine-tune only mask branch, freeze video branch and shared blocks",
            "use_case": "When you want to keep video generation quality unchanged",
            "code": """
for name, param in model.named_parameters():
    if 'mask_branch' not in name:
        param.requires_grad = False
            """,
            "trainable": "Mask branches (~650M params)",
            "frozen": "Video branches + Shared blocks + Embeddings (~1.35B params)"
        },
        {
            "name": "Strategy 2: Both Branches",
            "description": "Fine-tune both video and mask branches, freeze shared blocks",
            "use_case": "When you want to adapt both modalities while preserving cross-modality features",
            "code": """
for name, param in model.named_parameters():
    if 'shared_blocks' in name:
        param.requires_grad = False
            """,
            "trainable": "Video + Mask branches (~1.3B params)",
            "frozen": "Shared blocks + Embeddings (~350M params)"
        },
        {
            "name": "Strategy 3: Full Fine-tuning",
            "description": "Fine-tune all parameters",
            "use_case": "When you have large dataset and want maximum adaptation",
            "code": """
# All parameters trainable (default)
# No freezing needed
            """,
            "trainable": "All parameters (~2.0B params)",
            "frozen": "None"
        },
        {
            "name": "Strategy 4: LoRA Fine-tuning",
            "description": "Add LoRA adapters to attention layers",
            "use_case": "When you want parameter-efficient fine-tuning",
            "code": """
from peft import get_peft_model, LoraConfig

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["qkv", "proj"],
    lora_dropout=0.1
)
model = get_peft_model(model, lora_config)
            """,
            "trainable": "LoRA adapters (~10M params)",
            "frozen": "Base model (~2.0B params)"
        }
    ]

    for i, strategy in enumerate(strategies, 1):
        print(f"\n{strategy['name']}")
        print("-" * 100)
        print(f"Description: {strategy['description']}")
        print(f"Use Case:    {strategy['use_case']}")
        print(f"Trainable:   {strategy['trainable']}")
        print(f"Frozen:      {strategy['frozen']}")
        print(f"\nCode:")
        print(strategy['code'])

    print("="*100 + "\n")


def main():
    """Main function."""
    print("\n" + "="*100)
    print(" "*30 + "Dual-Flow Architecture Visualization")
    print("="*100)

    # Print mapping table
    print_mapping_table()

    # Print forward flow
    print_forward_flow()

    # Print training strategies
    print_training_strategies()

    # Summary
    print("="*100)
    print("Summary")
    print("="*100)
    print("\nThe dual-flow architecture provides:")
    print("  1. Efficient parameter sharing through shared blocks")
    print("  2. Specialized processing for video and mask modalities")
    print("  3. Warm start from pretrained video model")
    print("  4. Flexible training strategies for different use cases")
    print("\nFor initialization, run:")
    print("  python tools/init_dualflow_from_standard_dit.py --source_checkpoint <path> --output_checkpoint <path>")
    print("\nOr use the convenience script:")
    print("  bash tools/init_dualflow.sh")
    print("="*100 + "\n")


if __name__ == "__main__":
    main()
