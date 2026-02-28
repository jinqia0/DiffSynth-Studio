#!/usr/bin/env python3
"""
Convert WanModel weights to WanMaskModulationModel weights.

This script:
1. Loads WanModel weights from safetensors
2. Creates WanMaskModulationModel with same config
3. Initializes alpha parameters with small values near 0
4. Saves to new safetensors file
5. Computes and displays model hash

Usage:
    python tools/convert_wan_to_mask_modulation.py \\
        --input models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \\
        --output models/WanMaskModulation-1.3B/diffusion_pytorch_model.safetensors \\
        --alpha_init -2.0
"""

import sys
import argparse
import torch
from pathlib import Path
from safetensors.torch import save_file, load_file

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsynth.models.wan_video_dit import WanModel
from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel
from diffsynth.core.loader import hash_model_file


def parse_args():
    parser = argparse.ArgumentParser(
        description="Convert WanModel weights to WanMaskModulationModel"
    )
    parser.add_argument(
        "--input",
        type=str,
        required=True,
        help="Path to input WanModel safetensors file"
    )
    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Path to output WanMaskModulationModel safetensors file"
    )
    parser.add_argument(
        "--alpha_init",
        type=float,
        default=0.1,
        help="Initial value for alpha parameters (default: 0.1, relu(0.1) = 0.1)"
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default=None,
        help="Optional JSON file with model config (if not auto-detected)"
    )
    return parser.parse_args()


def detect_model_config(state_dict):
    """
    Detect model configuration from state dict.

    Args:
        state_dict: Model state dict

    Returns:
        Dict with model config
    """
    # Count layers
    num_layers = 0
    for key in state_dict.keys():
        if key.startswith("blocks.") and ".self_attn.q.weight" in key:
            layer_idx = int(key.split(".")[1])
            num_layers = max(num_layers, layer_idx + 1)

    # Detect dimensions
    if "blocks.0.self_attn.q.weight" in state_dict:
        q_weight = state_dict["blocks.0.self_attn.q.weight"]
        dim = q_weight.shape[0]
        # num_heads can be inferred from q_norm weight if exists
        # For now, use common configs
    else:
        raise ValueError("Cannot detect model config from state dict")

    # Common configs
    configs_map = {
        1536: {  # 1.3B model
            "dim": 1536,
            "num_heads": 12,
            "ffn_dim": 8960,
        },
        5120: {  # 14B model
            "dim": 5120,
            "num_heads": 40,
            "ffn_dim": 13824,
        }
    }

    if dim not in configs_map:
        raise ValueError(f"Unknown model size: dim={dim}")

    config = configs_map[dim]
    config["num_layers"] = num_layers
    config["eps"] = 1e-6
    config["has_image_input"] = False
    config["in_dim"] = 16
    config["out_dim"] = 16
    config["patch_size"] = [1, 2, 2]
    config["freq_dim"] = 256
    config["text_dim"] = 4096

    return config


def convert_weights(input_path, output_path, alpha_init=-2.0, model_config=None):
    """
    Convert WanModel weights to WanMaskModulationModel.

    Args:
        input_path: Path to input WanModel safetensors
        output_path: Path to output WanMaskModulationModel safetensors
        alpha_init: Initial value for alpha parameters
        model_config: Optional model config dict

    Returns:
        Tuple of (output_path, model_hash)
    """
    print("=" * 70)
    print("Converting WanModel to WanMaskModulationModel")
    print("=" * 70)

    # Load input weights
    print(f"\n1. Loading input weights from: {input_path}")
    input_state_dict = load_file(input_path)
    print(f"   ✓ Loaded {len(input_state_dict)} parameters")

    # Detect or load model config
    if model_config is None:
        print("\n2. Auto-detecting model configuration...")
        model_config = detect_model_config(input_state_dict)
    else:
        print("\n2. Using provided model configuration...")

    print(f"   Model config:")
    for key, value in model_config.items():
        print(f"     - {key}: {value}")

    # Create WanMaskModulationModel
    print("\n3. Creating WanMaskModulationModel...")
    mask_model = WanMaskModulationModel(**model_config)
    print(f"   ✓ Created model with {sum(p.numel() for p in mask_model.parameters()):,} parameters")

    # Load compatible weights
    print("\n4. Loading compatible weights...")
    missing_keys, unexpected_keys = mask_model.load_state_dict(
        input_state_dict, strict=False
    )

    # Filter expected missing keys (alpha parameters)
    expected_missing = [k for k in missing_keys if 'alpha' in k and 'blocks' in k]
    unexpected_missing = [k for k in missing_keys if k not in expected_missing]

    if unexpected_missing:
        print(f"   ⚠️  Warning: Unexpected missing keys:")
        for key in unexpected_missing[:5]:
            print(f"       - {key}")
        if len(unexpected_missing) > 5:
            print(f"       ... and {len(unexpected_missing) - 5} more")

    if unexpected_keys:
        print(f"   ⚠️  Warning: Unexpected keys in input:")
        for key in unexpected_keys[:5]:
            print(f"       - {key}")
        if len(unexpected_keys) > 5:
            print(f"       ... and {len(unexpected_keys) - 5} more")

    print(f"   ✓ Loaded {len(input_state_dict)} compatible parameters")
    print(f"   ✓ Found {len(expected_missing)} new alpha parameters")

    # Initialize alpha parameters
    print(f"\n5. Initializing alpha parameters with value {alpha_init}...")
    num_alpha = 0
    for name, param in mask_model.named_parameters():
        if 'alpha' in name and 'self_attn' in name and 'blocks' in name:
            # Initialize with small positive values
            # relu(alpha_init) determines the initial modulation strength
            # Recommended: 0.1 for weak modulation, 0.01 for very weak
            torch.nn.init.constant_(param, alpha_init)
            num_alpha += 1

    print(f"   ✓ Initialized {num_alpha} alpha parameters")
    print(f"   ✓ relu({alpha_init}) = {max(0.0, alpha_init):.4f}")

    # Get output state dict
    print("\n6. Preparing output state dict...")
    output_state_dict = mask_model.state_dict()

    # Convert to CPU and float32 for saving (common practice)
    output_state_dict = {k: v.cpu().to(torch.float32) for k, v in output_state_dict.items()}
    print(f"   ✓ Prepared {len(output_state_dict)} parameters")

    # Create output directory if needed
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save to safetensors
    print(f"\n7. Saving to: {output_path}")
    save_file(output_state_dict, str(output_path))
    print(f"   ✓ Saved successfully")

    # Compute hash
    print(f"\n8. Computing model hash...")
    model_hash = hash_model_file(str(output_path))
    print(f"   ✓ Model hash: {model_hash}")

    return str(output_path), model_hash


def main():
    args = parse_args()

    # Load model config if provided
    model_config = None
    if args.model_config:
        import json
        with open(args.model_config, 'r') as f:
            model_config = json.load(f)

    # Convert
    output_path, model_hash = convert_weights(
        args.input,
        args.output,
        alpha_init=args.alpha_init,
        model_config=model_config
    )

    # Summary
    print("\n" + "=" * 70)
    print("CONVERSION COMPLETE")
    print("=" * 70)
    print(f"Input:  {args.input}")
    print(f"Output: {output_path}")
    print(f"Hash:   {model_hash}")
    print("\nNext steps:")
    print("1. Add this hash to diffsynth/configs/model_configs.py:")
    print(f'   "model_hash": "{model_hash}",')
    print("2. Test loading the model:")
    print(f"   python -c \"from diffsynth.models.model_loader import ModelPool; pool = ModelPool(); pool.auto_load_model('{output_path}')\"")
    print("=" * 70)


if __name__ == "__main__":
    main()
