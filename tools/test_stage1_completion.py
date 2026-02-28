#!/usr/bin/env python3
"""
Test Stage 1 completion: Verify WanMaskModulationModel is registered in ModelPool.

This script verifies:
1. Model hash is correctly registered in model_configs.py
2. ModelPool can auto-load WanMaskModulationModel
3. Loaded model is the correct type
4. Forward pass works through ModelPool

Usage:
    python tools/test_stage1_completion.py
"""

import sys
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def test_hash_registration():
    """Test 1: Verify hash is registered"""
    print("\n" + "=" * 70)
    print("TEST 1: Hash Registration Check")
    print("=" * 70)

    from diffsynth.configs import MODEL_CONFIGS

    target_hash = "9f31a5621fb27475231a46ee24520892"

    # Search for the hash
    found = False
    for config in MODEL_CONFIGS:
        if config.get("model_hash") == target_hash:
            found = True
            print(f"✓ Hash found in MODEL_CONFIGS")
            print(f"  - model_name: {config['model_name']}")
            print(f"  - model_class: {config['model_class']}")
            if 'extra_kwargs' in config:
                print(f"  - extra_kwargs keys: {list(config['extra_kwargs'].keys())}")
            break

    if not found:
        print(f"✗ Hash not found in MODEL_CONFIGS!")
        print(f"  Expected hash: {target_hash}")
        return False

    return True


def test_modelpool_loading():
    """Test 2: Verify ModelPool can load the model"""
    print("\n" + "=" * 70)
    print("TEST 2: ModelPool Auto-Loading")
    print("=" * 70)

    model_path = "models/WanMask/WanMaskModulation-1.3B/diffusion_pytorch_model.safetensors"

    try:
        from diffsynth.models.model_loader import ModelPool

        print(f"Loading model from: {model_path}")

        model_pool = ModelPool()
        model_pool.auto_load_model(
            model_path,
            vram_config=model_pool.default_vram_config()
        )

        print(f"✓ Model loaded successfully by ModelPool")

        # Fetch the model
        dit = model_pool.fetch_model("wan_video_dit")

        if dit is None:
            print(f"✗ Failed to fetch model from pool")
            return False

        print(f"✓ Model fetched successfully")
        print(f"  - Type: {type(dit)}")
        print(f"  - Class name: {dit.__class__.__name__}")

        # Verify it's WanMaskModulationModel
        from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel

        if isinstance(dit, WanMaskModulationModel):
            print(f"✓ Model is WanMaskModulationModel")
        else:
            print(f"✗ Model type mismatch!")
            print(f"  Expected: WanMaskModulationModel")
            print(f"  Got: {type(dit)}")
            return False

        # Check model config
        print(f"\nModel configuration:")
        print(f"  - dim: {dit.dim}")
        print(f"  - num_heads: {dit.num_heads}")
        print(f"  - num_layers: {dit.num_layers}")
        print(f"  - ffn_dim: {dit.ffn_dim}")

        # Check alpha parameters
        alpha_params = [(name, param) for name, param in dit.named_parameters()
                       if 'alpha' in name and 'self_attn' in name and 'blocks' in name]

        # Count parameter tensors and scalar elements
        num_alpha_tensors = len(alpha_params)
        num_alpha_elements = sum(param.numel() for _, param in alpha_params)
        expected_tensors = dit.num_layers  # One alpha tensor per layer
        expected_elements = dit.num_layers * dit.num_heads  # Total scalar values

        print(f"\nAlpha parameters:")
        print(f"  - Parameter tensors: {num_alpha_tensors}")
        print(f"  - Expected tensors: {expected_tensors} ({dit.num_layers} layers)")
        print(f"  - Total scalar elements: {num_alpha_elements}")
        print(f"  - Expected elements: {expected_elements} ({dit.num_layers} layers × {dit.num_heads} heads)")

        # Verify counts
        if num_alpha_tensors != expected_tensors:
            print(f"✗ Alpha tensor count mismatch!")
            return False

        if num_alpha_elements != expected_elements:
            print(f"✗ Alpha element count mismatch!")
            return False

        # Check alpha tensor shape
        if len(alpha_params) > 0:
            _, first_alpha = alpha_params[0]
            expected_shape = (dit.num_heads, 1, 1)
            print(f"  - First alpha tensor: {alpha_params[0][0]}")
            print(f"  - Alpha tensor shape: {tuple(first_alpha.shape)}")
            print(f"  - Expected shape: {expected_shape}")

            if tuple(first_alpha.shape) != expected_shape:
                print(f"✗ Alpha tensor shape mismatch!")
                return False

        print(f"✓ Alpha parameter count and shape correct")

        return True

    except Exception as e:
        print(f"✗ ModelPool loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass():
    """Test 3: Verify forward pass through ModelPool-loaded model"""
    print("\n" + "=" * 70)
    print("TEST 3: Forward Pass")
    print("=" * 70)

    model_path = "models/WanMask/WanMaskModulation-1.3B/diffusion_pytorch_model.safetensors"

    try:
        from diffsynth.models.model_loader import ModelPool

        # Load model
        model_pool = ModelPool()
        model_pool.auto_load_model(
            model_path,
            vram_config=model_pool.default_vram_config()
        )
        dit = model_pool.fetch_model("wan_video_dit")
        dit.eval()

        # Create dummy inputs (use float32 for compatibility with avg_pool3d)
        B, C, T, H, W = 1, 16, 17, 60, 104
        x = torch.randn(B, C, T, H, W, dtype=torch.float32)
        mask = torch.randn(B, 1, T, H, W, dtype=torch.float32)
        timestep = torch.tensor([500])
        context = torch.randn(B, 256, 4096, dtype=torch.float32)

        print(f"Input shapes:")
        print(f"  - x: {x.shape}")
        print(f"  - mask: {mask.shape}")
        print(f"  - timestep: {timestep.shape}")
        print(f"  - context: {context.shape}")

        # Forward pass
        with torch.no_grad():
            output = dit(
                x=x,
                mask=mask,
                timestep=timestep,
                context=context,
            )

        print(f"\n✓ Forward pass successful")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Output range: [{output.min():.4f}, {output.max():.4f}]")

        # Verify shape
        if output.shape != x.shape:
            print(f"✗ Output shape mismatch!")
            return False

        return True

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("Stage 1 Completion Test: WanMaskModulationModel Registration")
    print("=" * 70)

    tests = [
        ("Hash Registration", test_hash_registration),
        ("ModelPool Auto-Loading", test_modelpool_loading),
        ("Forward Pass", test_forward_pass),
    ]

    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))

    # Summary
    print("\n" + "=" * 70)
    print("STAGE 1 VERIFICATION SUMMARY")
    print("=" * 70)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n" + "=" * 70)
        print("🎉 Stage 1 Complete!")
        print("=" * 70)
        print("\nWanMaskModulationModel is now registered in ModelPool and can be:")
        print("  1. Auto-loaded by hash")
        print("  2. Used with standard training scripts")
        print("  3. Converted from WanModel at runtime")
        print("\nNext: Proceed to Stage 2 (Pipeline Integration)")
        print("=" * 70)
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")
        print("Please fix the issues before proceeding to Stage 2.")
        return 1


if __name__ == "__main__":
    exit(main())
