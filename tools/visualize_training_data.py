#!/usr/bin/env python3
"""
Visualize training data saved from FlowMatchSFTLossDualFlowWithSave.

This script loads training data from pkl files and visualizes the tensors
by decoding them using VAE. It performs two tasks:
1. Saves frame-by-frame visualization for each pkl file
2. Creates a comparison grid plot across timesteps

Unified directory structure:
    intermediate_results/
        {experiment_name}/
            saved_data/      # Input: pkl files
            visualization/   # Output: visualization results

Auto-detect output directory:
- If input is 'intermediate_results/{experiment_name}/saved_data',
  output defaults to 'intermediate_results/{experiment_name}/visualization'
- If input is 'saved_training_data_{suffix}' (old structure),
  output defaults to 'visualization_output_{suffix}'
- Otherwise, output defaults to 'visualization_output'

Usage:
    # Using new unified structure (recommended)
    python visualize_training_data.py --pkl_path intermediate_results/training_lora_2/saved_data
    # → Output to intermediate_results/training_lora_2/visualization/

    # Process with custom output directory
    python visualize_training_data.py --pkl_path intermediate_results/training_lora_2/saved_data --output_dir my_output

    # Process a single pkl file
    python visualize_training_data.py --pkl_path intermediate_results/training_lora_2/saved_data/training_data_step_999.0.pkl

    # With custom frame interval
    python visualize_training_data.py --pkl_path intermediate_results/training_lora_2/saved_data --frame_interval 5

Output:
1. Individual frame visualization for each pkl file in subdirectories
2. Comparison grid plot: comparison_grid.png
   - Rows: different timesteps (max 8 rows)
   - Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]
   - Each cell: first frame visualization
"""

import argparse
import os
import pickle
import sys

import torch
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')  # Use non-interactive backend

from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig


def vae_output_to_image(vae_output):
    """Convert VAE output tensor (first frame) to PIL Image."""
    # vae_output shape: (B, C, T, H, W)
    # Extract first frame: (B, C, H, W)
    first_frame = vae_output[:, :, 0, :, :]
    # Convert from [-1, 1] to [0, 255]
    first_frame = (first_frame * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    first_frame = first_frame[0].cpu().numpy()  # (C, H, W)
    # Convert to (H, W, C)
    first_frame = first_frame.transpose(1, 2, 0)
    return Image.fromarray(first_frame)


def vae_output_to_video(vae_output):
    """Convert VAE output tensor to list of PIL Images."""
    # Transform from (B, C, T, H, W) to (T, H, W, C)
    vae_output = vae_output.permute(0, 2, 3, 4, 1)
    # Convert from [-1, 1] to [0, 255]
    vae_output = (vae_output * 127.5 + 128).clamp(0, 255).to(torch.uint8)
    vae_output = vae_output[0].cpu().numpy()  # (T, H, W, C)
    video = []
    for frame in vae_output:
        video.append(Image.fromarray(frame))
    return video


def decode_and_save(latents, vae, output_dir, data_name, frame_interval=10, device="cuda"):
    """
    Decode latent tensors using VAE and save frames.

    Args:
        latents: Latent tensor with shape (B, C, T, H, W)
        vae: VAE decoder
        output_dir: Directory to save output images
        data_name: Name of the data type (for folder naming)
        frame_interval: Save every Nth frame
        device: Device to use for decoding
    """
    os.makedirs(os.path.join(output_dir, data_name), exist_ok=True)

    print(f"Decoding {data_name}... Shape: {latents.shape}")

    with torch.no_grad():
        # Move to device
        latents = latents.to(device=device, dtype=torch.bfloat16)

        # Decode using VAE
        decoded = vae.decode(latents, device=device, tiled=True, tile_size=(30, 52), tile_stride=(15, 26))

        # Convert to video frames
        frames = vae_output_to_video(decoded)

        # Save frames at specified intervals
        num_frames = len(frames)
        saved_indices = list(range(0, num_frames, frame_interval))

        print(f"  Total frames: {num_frames}, Saving {len(saved_indices)} frames at indices {saved_indices}")

        for idx in saved_indices:
            frame = frames[idx]
            output_path = os.path.join(output_dir, data_name, f"frame_{idx:04d}.png")
            frame.save(output_path)
            print(f"  Saved: {output_path}")


def decode_first_frame(latents, vae, device="cuda"):
    """
    Decode latent tensor and return only the first frame as PIL Image.

    Args:
        latents: Latent tensor with shape (B, C, T, H, W)
        vae: VAE decoder
        device: Device to use for VAE decoding
    Returns:
        PIL Image of the first frame
    """
    with torch.no_grad():
        # Move to device
        latents = latents.to(device=device, dtype=torch.bfloat16)

        # Decode using VAE
        decoded = vae.decode(latents, device=device, tiled=True, tile_size=(30, 52), tile_stride=(15, 26))

        # Extract first frame
        return vae_output_to_image(decoded)


def create_comparison_plot(data_by_timestep, output_dir, filename="comparison_grid.png", figsize=(20, 12)):
    """
    Create a comparison plot grid.

    Rows: different timesteps
    Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]

    Args:
        data_by_timestep: List of dicts, each containing:
            - 'step': training step
            - 'timestep': timestep value
            - 'images': dict of PIL Images for each data type
        output_dir: Directory to save the plot
        filename: Output filename
        figsize: Figure size (width, height)
    """
    if not data_by_timestep:
        print("No data to plot")
        return

    # Column titles
    column_titles = [
        "mask_latents_original",
        "mask_latents_noisy",
        "mask_latent_pred",
        "training_target_mask",
        "mask_pred"
    ]

    num_rows = len(data_by_timestep)
    num_cols = len(column_titles)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    fig.suptitle("Training Data Comparison by Timestep", fontsize=16, fontweight='bold')

    # Handle single row case
    if num_rows == 1:
        axes = axes.reshape(1, -1)

    # Set column titles
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight='bold', pad=10)

    # Fill in the grid
    for row_idx, data in enumerate(data_by_timestep):
        timestep = data['timestep'].item()
        step = data['step']

        # Set row label (timestep) - more prominent
        axes[row_idx, 0].set_ylabel(
            f"Step {step}\nT={timestep:.1f}",
            fontsize=11,
            rotation=0,
            labelpad=45,
            ha='right',
            va='center',
            fontweight='bold'
        )

        # Plot each column
        for col_idx, data_type in enumerate(column_titles):
            if data_type in data['images']:
                axes[row_idx, col_idx].imshow(data['images'][data_type])
            axes[row_idx, col_idx].axis('off')

        # Add step/timestep text annotation on the first image for better visibility
        if 'mask_latents_original' in data['images']:
            # Position text at top-left corner of the image
            text_str = f"Step {step}\nTimestep: {timestep:.1f}"
            axes[row_idx, 0].text(
                5, 20, text_str,
                color='white',
                fontsize=9,
                fontweight='bold',
                ha='left',
                va='top',
                bbox=dict(
                    boxstyle='round,pad=0.3',
                    facecolor='black',
                    edgecolor='none',
                    alpha=0.6
                )
            )

    plt.tight_layout()

    # Save the plot
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, filename)
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def visualize_training_data(pkl_path, output_dir="visualization_output",
                           frame_interval=10, device="cuda", pipe=None):
    """
    Visualize training data from a pkl file.

    Args:
        pkl_path: Path to the pkl file containing training data
        output_dir: Directory to save visualization output
        frame_interval: Save every Nth frame
        device: Device to use for VAE decoding
        pipe: Existing pipeline (optional, reused across multiple files)
    Returns:
        Tuple of (pipeline object, data dict)
    """
    print(f"Loading training data from: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print(f"Training step: {data['step']}")
    print(f"Timestep: {data['timestep'].item()}")
    print()

    # Load VAE decoder (if not provided)
    if pipe is None:
        print("Loading VAE decoder...")
        # Use default Wan2.1-T2V-1.3B model configs
        model_configs = [
            ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="Wan2.1_VAE.pth"),
        ]
        # Create pipeline with VAE only
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
        )
        print(f"VAE loaded successfully on {device}")
        print()
    else:
        print("Using existing VAE decoder...")
        print()

    # Create output subdirectory for this pkl file
    pkl_filename = os.path.splitext(os.path.basename(pkl_path))[0]
    pkl_output_dir = os.path.join(output_dir, pkl_filename)

    # Decode and save each type of data
    data_types = [
        ("noise_mask", data["noise_mask"]),
        ("mask_latents_original", data["mask_latents_original"]),
        ("mask_latents_noisy", data["mask_latents_noisy"]),
        ("mask_latent_pred", data["mask_latent_pred"]),
        ("training_target_mask", data["training_target_mask"]),
        ("mask_pred", data["mask_pred"]),
    ]

    for data_name, latents in data_types:
        decode_and_save(latents, pipe.vae, pkl_output_dir, data_name, frame_interval, device)
        print()

    print(f"Visualization complete for {pkl_filename}!")
    print(f"Output saved to: {pkl_output_dir}")
    print("=" * 60)
    print()

    return pipe, data


def get_output_dir_from_input(input_path, default_output_dir="visualization_output"):
    """
    Auto-detect output directory name based on input path suffix.

    New unified structure:
        intermediate_results/{experiment_name}/saved_data/
        → intermediate_results/{experiment_name}/visualization/

    Old structure (backward compatible):
        saved_training_data_{suffix}/
        → visualization_output_{suffix}/

    Args:
        input_path: Path to pkl file or directory
        default_output_dir: Default output directory if no suffix detected
    Returns:
        Output directory name
    """
    import re

    # Get the base directory name
    if os.path.isfile(input_path):
        # For single file, use parent directory name
        base_dir = os.path.dirname(input_path)
        dir_name = os.path.basename(base_dir)
        parent_dir = os.path.dirname(base_dir)
    else:
        # For directory, use directory name
        dir_name = os.path.basename(input_path.rstrip(os.sep))
        parent_dir = os.path.dirname(input_path.rstrip(os.sep))

    # Check for new unified structure: intermediate_results/{experiment_name}/saved_data
    if dir_name == "saved_data" and parent_dir:
        # Extract experiment name from parent directory
        # parent_dir could be: intermediate_results/training_lora_2
        parent_dir_name = os.path.basename(parent_dir.rstrip(os.sep))
        base_dir_name = os.path.dirname(parent_dir.rstrip(os.sep))
        if base_dir_name:
            base_dir_name = os.path.basename(base_dir_name)
            if base_dir_name == "intermediate_results":
                # New structure: intermediate_results/{experiment_name}/saved_data
                # Output to: intermediate_results/{experiment_name}/visualization
                return os.path.join(parent_dir, "visualization")

    # Check if directory follows 'saved_training_data_{suffix}' pattern (old structure)
    pattern = r'^saved_training_data_(.+)$'
    match = re.match(pattern, dir_name)
    if match:
        suffix = match.group(1)
        return f"visualization_output_{suffix}"

    return default_output_dir


def find_pkl_files(input_path):
    """
    Find all pkl files in a directory or return a single file path.

    Args:
        input_path: Path to a pkl file or directory containing pkl files
    Returns:
        List of pkl file paths
    """
    if os.path.isfile(input_path):
        if input_path.endswith('.pkl'):
            return [input_path]
        else:
            print(f"Warning: {input_path} is not a .pkl file")
            return []
    elif os.path.isdir(input_path):
        # Find all pkl files in the directory
        pkl_files = sorted([
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if f.endswith('.pkl')
        ])
        if not pkl_files:
            print(f"Warning: No .pkl files found in {input_path}")
        return pkl_files
    else:
        print(f"Error: {input_path} is not a valid file or directory")
        return []


def create_comparison_from_pkl_files(pkl_files, output_dir, device="cuda", max_rows=8, pipe=None):
    """
    Create comparison plot from multiple pkl files.

    Each pkl file represents a different timestep.

    Args:
        pkl_files: List of pkl file paths
        output_dir: Directory to save comparison plot
        device: Device to use for VAE decoding
        max_rows: Maximum number of rows in the comparison grid
        pipe: Existing pipeline (optional, reused)
    """
    # Limit number of rows
    if len(pkl_files) > max_rows:
        print(f"Warning: Found {len(pkl_files)} pkl files, but limiting to {max_rows} rows")
        pkl_files = pkl_files[-max_rows:]
        print(f"Using last {len(pkl_files)} files for comparison")
    print()

    data_by_timestep = []
    data_types = [
        "mask_latents_original",
        "mask_latents_noisy",
        "mask_latent_pred",
        "training_target_mask",
        "mask_pred"
    ]

    # Process each pkl file
    for i, pkl_file in enumerate(pkl_files, 1):
        print(f"Processing file {i}/{len(pkl_files)} for comparison: {os.path.basename(pkl_file)}")
        print("-" * 60)

        with open(pkl_file, "rb") as f:
            data = pickle.load(f)

        step = data['step']
        timestep = data['timestep']

        print(f"  Training step: {step}")
        print(f"  Timestep: {timestep.item():.2f}")
        print()

        # Decode first frame for each data type
        images = {}
        for data_type in data_types:
            latents = data[data_type]
            print(f"  Decoding {data_type}...")
            images[data_type] = decode_first_frame(latents, pipe.vae, device)

        data_by_timestep.append({
            'step': step,
            'timestep': timestep,
            'images': images
        })
        print()

    # Sort by timestep
    data_by_timestep.sort(key=lambda x: x['timestep'].item())

    # Create comparison plot
    print("Creating comparison plot...")
    create_comparison_plot(
        data_by_timestep=data_by_timestep,
        output_dir=output_dir,
        filename="comparison_grid.png"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize training data from FlowMatchSFTLossDualFlowWithSave"
    )
    parser.add_argument(
        "--pkl_path",
        type=str,
        required=True,
        help="Path to a pkl file or directory containing pkl files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save visualization output (default: auto-detected from input path, or 'visualization_output')"
    )
    parser.add_argument(
        "--frame_interval",
        type=int,
        default=10,
        help="Save every Nth frame (default: 10)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=["cuda", "cpu"],
        help="Device to use for VAE decoding (default: cuda)"
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=8,
        help="Maximum number of rows in comparison grid (default: 8)"
    )

    args = parser.parse_args()

    # Check if input path exists
    if not os.path.exists(args.pkl_path):
        print(f"Error: {args.pkl_path} does not exist")
        sys.exit(1)

    # Auto-detect output directory if not specified
    if args.output_dir is None:
        args.output_dir = get_output_dir_from_input(args.pkl_path)
        print(f"Auto-detected output directory: {args.output_dir}")
    print()

    # Find all pkl files
    pkl_files = find_pkl_files(args.pkl_path)
    if not pkl_files:
        print("Error: No valid pkl files found")
        sys.exit(1)

    print(f"Found {len(pkl_files)} pkl file(s) to process")
    print("=" * 60)
    print()

    # Phase 1: Decode and save frames for all pkl files
    print("Phase 1: Saving individual frame visualizations")
    print("-" * 60)
    print()
    pipe = None
    for i, pkl_file in enumerate(pkl_files, 1):
        print(f"Processing file {i}/{len(pkl_files)}: {os.path.basename(pkl_file)}")
        print("-" * 60)
        pipe, _ = visualize_training_data(
            pkl_path=pkl_file,
            output_dir=args.output_dir,
            frame_interval=args.frame_interval,
            device=args.device,
            pipe=pipe
        )

    # Phase 2: Create comparison plot
    print()
    print("=" * 60)
    print("Phase 2: Creating comparison grid plot")
    print("-" * 60)
    print("Creating comparison plot grid:")
    print("  - Rows: different timesteps (max {} rows)".format(args.max_rows))
    print("  - Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]")
    print("  - Each cell: first frame visualization")
    print()
    create_comparison_from_pkl_files(
        pkl_files=pkl_files,
        output_dir=args.output_dir,
        device=args.device,
        max_rows=args.max_rows,
        pipe=pipe
    )

    print()
    print("=" * 60)
    print(f"All {len(pkl_files)} file(s) processed successfully!")
    print(f"Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
