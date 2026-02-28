#!/usr/bin/env python3
"""
Test mask modulation pipeline initialization.

This script verifies:
1. Pipeline can be initialized with WanMaskModulationModel
2. All required models (VAE, text encoder, DiT) load correctly
3. Pipeline units process inputs correctly
4. Forward pass works with mask input

Usage:
    python tools/test_mask_modulation_pipeline.py
"""

import sys
import torch
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.core import ModelConfig


def test_pipeline_initialization():
    """Test 1: Verify pipeline can be initialized with mask modulation model"""
    print("\n" + "=" * 70)
    print("TEST 1: Pipeline Initialization")
    print("=" * 70)

    try:
        # Model configurations
        model_configs = [
            # VAE
            ModelConfig(
                model_id="DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                origin_file_pattern="Wan2.1_VAE.safetensors",
                skip_download=True,
            ),
            # Text Encoder
            ModelConfig(
                model_id="DiffSynth-Studio/Wan-Series-Converted-Safetensors",
                origin_file_pattern="models_t5_umt5-xxl-enc-bf16.safetensors",
                skip_download=True,
            ),
            ModelConfig(
                model_id="WanMask/WanMaskModulation-1.3B",
                origin_file_pattern="diffusion_pytorch_model*.safetensors",
                skip_download=True,
            ),
        ]

        tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/", skip_download=True)

        print("Creating pipeline with model configs:")
        for i, config in enumerate(model_configs):
            print(f"  {i+1}. {config.model_id}/{config.origin_file_pattern}")

        # Initialize pipeline
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device="cpu",  # Use CPU for testing
            model_configs=model_configs,
            redirect_common_files=False,
            vram_limit=None,
            tokenizer_config=tokenizer_config,
        )

        print(f"✓ Pipeline initialized successfully")
        print(f"  - Device: {pipe.device}")
        print(f"  - Dtype: {pipe.torch_dtype}")

        return True, pipe

    except Exception as e:
        print(f"✗ Pipeline initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False, None


def test_model_loading(pipe):
    """Test 2: Verify all required models are loaded"""
    print("\n" + "=" * 70)
    print("TEST 2: Model Loading")
    print("=" * 70)

    try:
        # Check VAE
        if pipe.vae is None:
            print(f"✗ VAE not loaded")
            return False
        print(f"✓ VAE loaded")
        print(f"  - Type: {type(pipe.vae).__name__}")
        print(f"  - Upsampling factor: {pipe.vae.upsampling_factor}")

        # Check Text Encoder
        if pipe.text_encoder is None:
            print(f"✗ Text encoder not loaded")
            return False
        print(f"✓ Text encoder loaded")
        print(f"  - Type: {type(pipe.text_encoder).__name__}")

        # Check DiT
        if pipe.dit is None:
            print(f"✗ DiT not loaded")
            return False
        print(f"✓ DiT loaded")
        print(f"  - Type: {type(pipe.dit).__name__}")
        print(f"  - Class: {pipe.dit.__class__.__module__}.{pipe.dit.__class__.__name__}")

        # Verify it's WanMaskModulationModel
        from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel

        if not isinstance(pipe.dit, WanMaskModulationModel):
            print(f"✗ DiT is not WanMaskModulationModel!")
            print(f"  Expected: WanMaskModulationModel")
            print(f"  Got: {type(pipe.dit)}")
            return False

        print(f"✓ DiT is WanMaskModulationModel")

        # Check DiT configuration
        print(f"\nDiT configuration:")
        print(f"  - dim: {pipe.dit.dim}")
        print(f"  - num_heads: {pipe.dit.num_heads}")
        print(f"  - num_layers: {pipe.dit.num_layers}")
        print(f"  - ffn_dim: {pipe.dit.ffn_dim}")

        # Check alpha parameters
        alpha_params = [(name, param) for name, param in pipe.dit.named_parameters()
                       if 'alpha' in name and 'self_attn' in name and 'blocks' in name]

        num_alpha_tensors = len(alpha_params)
        num_alpha_elements = sum(param.numel() for _, param in alpha_params)

        print(f"\nAlpha parameters:")
        print(f"  - Parameter tensors: {num_alpha_tensors}")
        print(f"  - Total scalar elements: {num_alpha_elements}")
        print(f"  - Expected: {pipe.dit.num_layers} tensors, {pipe.dit.num_layers * pipe.dit.num_heads} elements")

        if num_alpha_tensors != pipe.dit.num_layers:
            print(f"✗ Alpha parameter count mismatch!")
            return False

        if num_alpha_elements != pipe.dit.num_layers * pipe.dit.num_heads:
            print(f"✗ Alpha element count mismatch!")
            return False

        print(f"✓ Alpha parameters verified")

        return True

    except Exception as e:
        print(f"✗ Model loading verification failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_tokenizer(pipe):
    """Test 3: Verify tokenizer works"""
    print("\n" + "=" * 70)
    print("TEST 3: Tokenizer")
    print("=" * 70)

    try:
        if pipe.tokenizer is None:
            print(f"✗ Tokenizer not loaded")
            return False

        # Test tokenization
        test_prompt = "A beautiful sunset over the ocean"
        ids, mask = pipe.tokenizer(test_prompt, return_mask=True, add_special_tokens=True)

        print(f"✓ Tokenizer loaded and working")
        print(f"  - Test prompt: '{test_prompt}'")
        print(f"  - Token IDs shape: {ids.shape}")
        print(f"  - Mask shape: {mask.shape}")

        return True

    except Exception as e:
        print(f"✗ Tokenizer test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_forward_pass(pipe):
    """Test 4: Verify forward pass with mask input"""
    print("\n" + "=" * 70)
    print("TEST 4: Forward Pass with Mask")
    print("=" * 70)

    try:
        # Create dummy inputs
        B, C, T, H, W = 1, 16, 17, 60, 104

        print(f"Creating dummy inputs:")
        print(f"  - Latents: ({B}, {C}, {T}, {H}, {W})")
        print(f"  - Mask: ({B}, 1, {T}, {H}, {W})")

        x = torch.randn(B, C, T, H, W, dtype=torch.float32)
        mask = torch.randn(B, 1, T, H, W, dtype=torch.float32)
        timestep = torch.tensor([500], dtype=torch.float32)
        context = torch.randn(B, 256, 4096, dtype=torch.float32)

        print(f"\nRunning forward pass...")

        # Move model to CPU and set to eval mode
        pipe.dit.to("cpu")
        pipe.dit.eval()

        with torch.no_grad():
            output = pipe.dit(
                x=x,
                mask=mask,
                timestep=timestep,
                context=context,
            )

        print(f"✓ Forward pass successful")
        print(f"  - Output shape: {output.shape}")
        print(f"  - Expected shape: {x.shape}")
        print(f"  - Output range: [{output.min():.4f}, {output.max():.4f}]")
        print(f"  - Output mean: {output.mean():.4f}")
        print(f"  - Output std: {output.std():.4f}")

        # Verify output shape
        if output.shape != x.shape:
            print(f"✗ Output shape mismatch!")
            return False

        print(f"✓ Output shape matches input")

        return True

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_mask_alignment(pipe):
    """Test 5: Verify mask alignment function"""
    print("\n" + "=" * 70)
    print("TEST 5: Mask Alignment")
    print("=" * 70)

    try:
        from diffsynth.models.wan_video_dit_mask_modulation import align_mask_to_attention_global

        # Create dummy mask
        B, F, H, W = 1, 17, 480, 832
        mask = torch.randn(B, 1, F, H, W, dtype=torch.float32)

        print(f"Input mask shape: {mask.shape}")
        print(f"Patch size: {pipe.dit.patch_size}")
        print(f"Num heads: {pipe.dit.num_heads}")

        # Align mask
        aligned_mask = align_mask_to_attention_global(
            mask=mask,
            num_heads=pipe.dit.num_heads,
            patch_size=pipe.dit.patch_size
        )

        # Calculate expected sequence length
        pf, ph, pw = pipe.dit.patch_size
        f = F // pf
        h = H // ph
        w = W // pw
        s = f * h * w

        print(f"\nAligned mask shape: {aligned_mask.shape}")
        print(f"Expected shape: ({B}, {pipe.dit.num_heads}, {s}, {s})")

        expected_shape = (B, pipe.dit.num_heads, s, s)
        if tuple(aligned_mask.shape) != expected_shape:
            print(f"✗ Aligned mask shape mismatch!")
            return False

        print(f"✓ Mask alignment successful")
        print(f"  - Sequence length: {s}")
        print(f"  - Grid size: ({f}, {h}, {w})")

        return True

    except Exception as e:
        print(f"✗ Mask alignment failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all tests"""
    print("\n" + "=" * 70)
    print("Mask Modulation Pipeline Verification")
    print("=" * 70)

    tests = [
        ("Pipeline Initialization", test_pipeline_initialization),
    ]

    results = []
    pipe = None

    # Run initialization test first
    for test_name, test_func in tests:
        try:
            if test_name == "Pipeline Initialization":
                result, pipe = test_func()
                results.append((test_name, result))
            else:
                result = test_func(pipe)
                results.append((test_name, result))
        except Exception as e:
            print(f"\n✗ Test '{test_name}' crashed: {e}")
            results.append((test_name, False))

    # Run remaining tests if pipeline was initialized
    if pipe is not None:
        remaining_tests = [
            ("Model Loading", test_model_loading),
            ("Tokenizer", test_tokenizer),
            ("Forward Pass with Mask", test_forward_pass),
            ("Mask Alignment", test_mask_alignment),
        ]

        for test_name, test_func in remaining_tests:
            try:
                result = test_func(pipe)
                results.append((test_name, result))
            except Exception as e:
                print(f"\n✗ Test '{test_name}' crashed: {e}")
                results.append((test_name, False))

    # Summary
    print("\n" + "=" * 70)
    print("VERIFICATION SUMMARY")
    print("=" * 70)

    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{status}: {test_name}")

    passed = sum(1 for _, r in results if r)
    total = len(results)

    print(f"\nTotal: {passed}/{total} tests passed")

    if passed == total:
        print("\n" + "=" * 70)
        print("🎉 All Tests Passed!")
        print("=" * 70)
        print("\nMask modulation pipeline is ready to use:")
        print("  1. Pipeline can be initialized with WanMaskModulationModel")
        print("  2. All models load correctly")
        print("  3. Forward pass works with mask input")
        print("  4. Mask alignment works correctly")
        print("\nNext: Test full inference pipeline")
        print("=" * 70)
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed.")
        print("Please fix the issues before using the pipeline.")
        return 1


if __name__ == "__main__":
    exit(main())
