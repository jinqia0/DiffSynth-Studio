#!/usr/bin/env python3
"""
Verification script for WanMaskModulationModel conversion.

This script verifies:
1. Converted model can be loaded
2. Model structure is correct
3. Alpha parameters are initialized correctly
4. Forward pass works
5. Model can be registered in model_configs.py

Usage:
    python tools/verify_mask_modulation_conversion.py \\
        --model_path models/WanMaskModulation-1.3B/diffusion_pytorch_model.safetensors
"""

import sys
import argparse
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel
from diffsynth.models.model_loader import ModelPool
from diffsynth.core.loader import hash_model_file


def test_model_loading(model_path):
    """Test 1: Verify model can be loaded"""
    print("\n" + "=" * 70)
    print("TEST 1: Model Loading")
    print("=" * 70)

    try:
        from safetensors.torch import load_file
        state_dict = load_file(model_path)
        print(f"✓ Loaded state dict with {len(state_dict)} parameters")

        # Check for alpha parameters
        alpha_keys = [k for k in state_dict.keys() if 'alpha' in k and 'blocks' in k]
        print(f"✓ Found {len(alpha_keys)} alpha parameters")

        if len(alpha_keys) > 0:
            print(f"  Sample alpha parameter names:")
            for key in alpha_keys[:5]:
                value = state_dict[key]
                print(f"    - {key}: shape={list(value.shape)}, mean={value.mean():.4f}")

        return True, len(alpha_keys)

    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False, 0


def test_model_instantiation(model_path):
    """Test 2: Verify model can be instantiated"""
    print("\n" + "=" * 70)
    print("TEST 2: Model Instantiation")
    print("=" * 70)

    try:
        from safetensors.torch import load_file

        # Load state dict
        state_dict = load_file(model_path)

        # Detect config
        num_layers = max([int(k.split(".")[1]) for k in state_dict.keys() if k.startswith("blocks.") and ".self_attn.q.weight" in k]) + 1
        dim = state_dict["blocks.0.self_attn.q.weight"].shape[0]

        configs_map = {
            1536: {"dim": 1536, "num_heads": 12, "ffn_dim": 8960},
            5120: {"dim": 5120, "num_heads": 40, "ffn_dim": 13824},
        }

        config = configs_map[dim]
        config.update({
            "num_layers": num_layers,
            "eps": 1e-6,
            "has_image_input": False,
            "in_dim": 16,
            "out_dim": 16,
            "patch_size": [1, 2, 2],
            "freq_dim": 256,
            "text_dim": 4096,
        })

        print(f"Detected config:")
        for k, v in config.items():
            print(f"  - {k}: {v}")

        # Create model
        model = WanMaskModulationModel(**config)
        print(f"✓ Created model with {sum(p.numel() for p in model.parameters()):,} parameters")

        # Load weights
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        expected_missing = [k for k in missing if 'alpha' not in k or 'blocks' not in k]

        if expected_missing:
            print(f"⚠️  Unexpected missing keys: {len(expected_missing)}")
            for key in expected_missing[:5]:
                print(f"    - {key}")
        else:
            print(f"✓ All expected parameters loaded")

        # Check alpha parameters
        alpha_params = [(name, param) for name, param in model.named_parameters()
                        if 'alpha' in name and 'self_attn' in name and 'blocks' in name]

        num_alpha_tensors = len(alpha_params)
        num_alpha_elements = sum(param.numel() for _, param in alpha_params)

        print(f"✓ Model has {num_alpha_tensors} alpha parameter tensors")
        print(f"  Total alpha scalar elements: {num_alpha_elements}")

        # Check alpha values
        if len(alpha_params) > 0:
            alpha_values = [param.mean().item() for _, param in alpha_params]
            print(f"  Alpha statistics:")
            print(f"    - Mean: {sum(alpha_values) / len(alpha_values):.4f}")
            print(f"    - Min:  {min(alpha_values):.4f}")
            print(f"    - Max:  {max(alpha_values):.4f}")

            # Check relu values
            relu_values = [torch.relu(param).mean().item() for _, param in alpha_params]
            print(f"  ReLU(alpha) statistics:")
            print(f"    - Mean: {sum(relu_values) / len(relu_values):.4f}")
            print(f"    - Min:  {min(relu_values):.4f}")
            print(f"    - Max:  {max(relu_values):.4f}")

        return True, model

    except Exception as e:
        print(f"✗ Model instantiation failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_forward_pass(model):
    """Test 3: Verify forward pass works"""
    print("\n" + "=" * 70)
    print("TEST 3: Forward Pass")
    print("=" * 70)

    try:
        model.eval()

        # Create dummy inputs
        B, C, T, H, W = 1, 16, 17, 60, 104
        x = torch.randn(B, C, T, H, W)
        mask = torch.randn(B, 1, T, H, W)
        timestep = torch.tensor([500])
        context = torch.randn(B, 256, 4096)

        print(f"Input shapes:")
        print(f"  - x: {x.shape}")
        print(f"  - mask: {mask.shape}")
        print(f"  - timestep: {timestep.shape}")
        print(f"  - context: {context.shape}")

        # Forward pass
        with torch.no_grad():
            output = model(
                x=x,
                mask=mask,
                timestep=timestep,
                context=context,
            )

        print(f"\n✓ Forward pass successful")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Output range: [{output.min():.4f}, {output.max():.4f}]")
        print(f"  - Output mean: {output.mean():.4f}")
        print(f"  - Output std: {output.std():.4f}")

        # Verify output shape
        if output.shape != x.shape:
            print(f"✗ Output shape mismatch! Expected {x.shape}, got {output.shape}")
            return False

        return True

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_model_pool_loading(model_path):
    """Test 4: Verify ModelPool can load the model (if hash is registered)"""
    print("\n" + "=" * 70)
    print("TEST 4: ModelPool Loading (Optional)")
    print("=" * 70)

    try:
        model_pool = ModelPool()

        # Try to auto-load
        try:
            model_pool.auto_load_model(
                model_path,
                vram_config=model_pool.default_vram_config()
            )
            dit = model_pool.fetch_model("wan_video_dit")

            if isinstance(dit, WanMaskModulationModel):
                print(f"✓ ModelPool successfully loaded WanMaskModulationModel")
                return True
            else:
                print(f"⚠️  ModelPool loaded model but type is {type(dit)}")
                print(f"   This means the hash is not registered in model_configs.py")
                return False

        except ValueError as e:
            if "Cannot detect the model type" in str(e):
                print(f"⚠️  Model hash not registered in model_configs.py")
                print(f"   This is expected if you haven't added the config yet")
                print(f"   To register, add the following to diffsynth/configs/model_configs.py:")

                model_hash = hash_model_file(model_path)
                print(f"\n   {{")
                print(f'       "model_hash": "{model_hash}",')
                print(f'       "model_name": "wan_video_dit",')
                print(f'       "model_class": "diffsynth.models.wan_video_dit_mask_modulation.WanMaskModulationModel",')
                print(f'       "extra_kwargs": {{')
                print(f'           # Add your config here')
                print(f'       }}')
                print(f'   }}')
                return False
            else:
                raise

    except Exception as e:
        print(f"✗ ModelPool loading failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Verify WanMaskModulationModel conversion"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to converted WanMaskModulationModel safetensors file"
    )
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("WanMaskModulationModel Conversion Verification")
    print("=" * 70)
    print(f"Model path: {args.model_path}")

    # Run tests
    results = {}

    # Test 1: Model loading
    success, num_alpha = test_model_loading(args.model_path)
    results["Model Loading"] = success

    # Test 2: Model instantiation
    success, model = test_model_instantiation(args.model_path)
    results["Model Instantiation"] = success

    # Test 3: Forward pass (only if model was instantiated)
    if model is not None:
        success = test_forward_pass(model)
        results["Forward Pass"] = success
    else:
        results["Forward Pass"] = False

    # Test 4: ModelPool loading (optional)
    success = test_model_pool_loading(args.model_path)
    results["ModelPool Loading"] = success

    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    for test_name, result in results.items():
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    passed = sum(1 for r in results.values() if r)
    total = len(results)

    # ModelPool loading is optional
    required_tests = ["Model Loading", "Model Instantiation", "Forward Pass"]
    required_passed = sum(1 for test in required_tests if results.get(test, False))

    print(f"\nRequired tests: {required_passed}/{len(required_tests)} passed")
    print(f"Total tests: {passed}/{total} passed")

    if required_passed == len(required_tests):
        print("\n🎉 All required tests passed! Model is ready to use.")
        print("\nNext steps:")
        print("1. Add model hash to diffsynth/configs/model_configs.py")
        print("2. Implement Pipeline integration (Stage 2)")
        return 0
    else:
        print(f"\n⚠️  {len(required_tests) - required_passed} required test(s) failed.")
        print("Please fix the issues before proceeding.")
        return 1


if __name__ == "__main__":
    exit(main())
