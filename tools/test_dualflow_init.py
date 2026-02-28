#!/usr/bin/env python3
"""
Test script to verify dual-flow model initialization.

This script:
1. Creates a standard WanModel and a WanMaskModelDualFlow
2. Initializes dual-flow from standard using the mapping logic
3. Verifies parameter shapes and values match expectations
4. Tests forward pass compatibility

Usage:
    python tools/test_dualflow_init.py
"""

import torch
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_dit_mask_dualflow import WanMaskModelDualFlow


def create_test_models():
    """Create test models with Wan2.1-T2V-1.3B configuration."""
    config = {
        'has_image_input': False,
        'patch_size': [1, 2, 2],
        'in_dim': 16,
        'dim': 1536,
        'ffn_dim': 8960,
        'freq_dim': 256,
        'text_dim': 4096,
        'out_dim': 16,
        'num_heads': 12,
        'num_layers': 30,
        'eps': 1e-06
    }

    print("Creating standard WanModel...")
    standard_model = WanModel(**config)

    print("Creating WanMaskModelDualFlow...")
    dualflow_config = config.copy()
    dualflow_config.pop('num_layers')  # Remove num_layers, use branch configs instead
    dualflow_config.update({
        'first_branch_blocks': 10,
        'shared_blocks': 10,
        'second_branch_blocks': 10,
    })
    dualflow_model = WanMaskModelDualFlow(**dualflow_config)

    return standard_model, dualflow_model


def map_standard_to_dualflow_model(standard_model, dualflow_model):
    """Map parameters from standard model to dual-flow model."""
    standard_dict = standard_model.state_dict()
    dualflow_dict = dualflow_model.state_dict()

    print(f"\nStandard model parameters: {len(standard_dict)}")
    print(f"Dual-flow model parameters: {len(dualflow_dict)}")

    # Create mapping
    new_dict = {}

    # Copy non-block parameters
    for key in standard_dict.keys():
        if not key.startswith("blocks."):
            if key in dualflow_dict:
                new_dict[key] = standard_dict[key].clone()

    # Map blocks
    block_keys = [k for k in standard_dict.keys() if k.startswith("blocks.")]
    for key in block_keys:
        parts = key.split(".")
        block_idx = int(parts[1])
        suffix = ".".join(parts[2:])

        # Map according to architecture
        if block_idx < 10:
            # First branch
            video_key = f"first_video_branch.{block_idx}.{suffix}"
            mask_key = f"first_mask_branch.{block_idx}.{suffix}"
            if video_key in dualflow_dict:
                new_dict[video_key] = standard_dict[key]
            if mask_key in dualflow_dict:
                new_dict[mask_key] = standard_dict[key].clone()

        elif block_idx < 20:
            # Shared blocks
            local_idx = block_idx - 10
            shared_key = f"shared_blocks.{local_idx}.{suffix}"
            if shared_key in dualflow_dict:
                new_dict[shared_key] = standard_dict[key]

        else:
            # Second branch
            local_idx = block_idx - 20
            video_key = f"second_video_branch.{local_idx}.{suffix}"
            mask_key = f"second_mask_branch.{local_idx}.{suffix}"
            if video_key in dualflow_dict:
                new_dict[video_key] = standard_dict[key]
            if mask_key in dualflow_dict:
                new_dict[mask_key] = standard_dict[key].clone()

    # Load into dual-flow model
    missing, unexpected = dualflow_model.load_state_dict(new_dict, strict=False)

    print(f"\nParameters mapped: {len(new_dict)}")
    print(f"Missing keys: {len(missing)}")
    print(f"Unexpected keys: {len(unexpected)}")

    if missing:
        print(f"\nMissing keys (first 10):")
        for key in list(missing)[:10]:
            print(f"  - {key}")

    return dualflow_model


def test_forward_pass(dualflow_model):
    """Test forward pass with dummy data."""
    print("\n" + "="*80)
    print("Testing forward pass...")
    print("="*80)

    batch_size = 2
    channels = 16
    frames = 8
    height = 32
    width = 32

    # Create dummy inputs
    x = torch.randn(batch_size, channels, frames, height, width)
    mask = torch.randn(batch_size, 1, frames, height, width)
    timestep = torch.randint(0, 1000, (batch_size,))
    context = torch.randn(batch_size, 77, 4096)

    print(f"\nInput shapes:")
    print(f"  x: {x.shape}")
    print(f"  mask: {mask.shape}")
    print(f"  timestep: {timestep.shape}")
    print(f"  context: {context.shape}")

    # Forward pass
    dualflow_model.eval()
    with torch.no_grad():
        try:
            video_pred, mask_pred = dualflow_model(
                x=x,
                mask=mask,
                timestep=timestep,
                context=context,
                use_gradient_checkpointing=False
            )
            print(f"\nOutput shapes:")
            print(f"  video_pred: {video_pred.shape}")
            print(f"  mask_pred: {mask_pred.shape}")
            print("\n✓ Forward pass successful!")
            return True
        except Exception as e:
            print(f"\n✗ Forward pass failed: {e}")
            import traceback
            traceback.print_exc()
            return False


def verify_parameter_independence():
    """Verify that mask branch parameters are independent copies."""
    print("\n" + "="*80)
    print("Verifying parameter independence...")
    print("="*80)

    standard_model, dualflow_model = create_test_models()
    dualflow_model = map_standard_to_dualflow_model(standard_model, dualflow_model)

    # Check that video and mask branches have same initial values
    # but are different tensors (independent)
    state_dict = dualflow_model.state_dict()

    checks = [
        ("first_video_branch.0.self_attn.qkv.weight", "first_mask_branch.0.self_attn.qkv.weight"),
        ("second_video_branch.0.self_attn.qkv.weight", "second_mask_branch.0.self_attn.qkv.weight"),
    ]

    all_passed = True
    for video_key, mask_key in checks:
        video_param = state_dict[video_key]
        mask_param = state_dict[mask_key]

        # Check values are equal
        values_equal = torch.allclose(video_param, mask_param, rtol=1e-5)

        # Check they are different tensors
        different_tensors = video_param.data_ptr() != mask_param.data_ptr()

        print(f"\n{video_key}")
        print(f"  vs {mask_key}")
        print(f"  Values equal: {values_equal}")
        print(f"  Independent tensors: {different_tensors}")

        if values_equal and different_tensors:
            print("  ✓ PASS")
        else:
            print("  ✗ FAIL")
            all_passed = False

    return all_passed


def main():
    print("="*80)
    print("Dual-Flow Model Initialization Test")
    print("="*80)

    # Test 1: Create models
    print("\nTest 1: Model creation")
    print("-"*80)
    try:
        standard_model, dualflow_model = create_test_models()
        print("✓ Models created successfully")
    except Exception as e:
        print(f"✗ Model creation failed: {e}")
        return

    # Test 2: Parameter mapping
    print("\nTest 2: Parameter mapping")
    print("-"*80)
    try:
        dualflow_model = map_standard_to_dualflow_model(standard_model, dualflow_model)
        print("✓ Parameters mapped successfully")
    except Exception as e:
        print(f"✗ Parameter mapping failed: {e}")
        import traceback
        traceback.print_exc()
        return

    # Test 3: Forward pass
    print("\nTest 3: Forward pass")
    print("-"*80)
    forward_pass_ok = test_forward_pass(dualflow_model)

    # Test 4: Parameter independence
    print("\nTest 4: Parameter independence")
    print("-"*80)
    independence_ok = verify_parameter_independence()

    # Summary
    print("\n" + "="*80)
    print("Test Summary")
    print("="*80)
    print(f"Model creation: ✓ PASS")
    print(f"Parameter mapping: ✓ PASS")
    print(f"Forward pass: {'✓ PASS' if forward_pass_ok else '✗ FAIL'}")
    print(f"Parameter independence: {'✓ PASS' if independence_ok else '✗ FAIL'}")

    if forward_pass_ok and independence_ok:
        print("\n✓ All tests passed!")
        print("\nYou can now use tools/init_dualflow_from_standard_dit.py")
        print("to initialize your dual-flow model from a checkpoint.")
    else:
        print("\n✗ Some tests failed. Please review the errors above.")

    print("="*80 + "\n")


if __name__ == "__main__":
    main()
