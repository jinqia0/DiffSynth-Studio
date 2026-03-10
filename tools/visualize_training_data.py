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

    # Compare only mode (fast, no individual frames)
    python visualize_training_data.py --pkl_path intermediate_results/training_lora_2/saved_data --compare_only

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
                           frame_interval=10, device="cuda", pipe=None,
                           decode_for_comparison=False):
    """
    Visualize training data from a pkl file.

    Args:
        pkl_path: Path to the pkl file containing training data
        output_dir: Directory to save visualization output
        frame_interval: Save every Nth frame
        device: Device to use for VAE decoding
        pipe: Existing pipeline (optional, reused across multiple files)
        decode_for_comparison: If True, also decode first frames for comparison
    Returns:
        Tuple of (pipeline object, data dict, comparison_images dict or None)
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

    # Initialize comparison images if needed
    comparison_images = None
    if decode_for_comparison:
        data_types_for_comparison = [
            "mask_latents_original",
            "mask_latents_noisy",
            "mask_latent_pred",
            "training_target_mask",
            "mask_pred"
        ]
        comparison_images = {}
        print("Decoding first frames for comparison...")
        for data_type in data_types_for_comparison:
            latents = data[data_type]
            print(f"  Decoding {data_type}...")
            comparison_images[data_type] = decode_first_frame(latents, pipe.vae, device)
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

    return pipe, data, comparison_images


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


def select_pkl_files_for_comparison(pkl_files, max_rows=8, strategy="spread"):
    """
    Select pkl files for comparison based on timestep values.

    Strategies:
    - "spread": Select files to maximize timestep coverage (default)
    - "uniform": Select uniformly spaced timesteps
    - "last": Select the last N files

    Args:
        pkl_files: List of all pkl file paths
        max_rows: Maximum number of files to select
        strategy: Selection strategy ('spread', 'uniform', 'last')
    Returns:
        List of selected pkl file paths with timesteps
    """
    if len(pkl_files) <= max_rows:
        return pkl_files

    # Load timesteps from all pkl files
    print(f"Analyzing {len(pkl_files)} pkl files for timestep selection...")
    file_info = []
    for pkl_file in pkl_files:
        try:
            with open(pkl_file, "rb") as f:
                data = pickle.load(f)
            file_info.append({
                'path': pkl_file,
                'timestep': data['timestep'].item(),
                'step': data['step']
            })
        except Exception as e:
            print(f"Warning: Failed to load {pkl_file}: {e}")
            continue

    # Sort by timestep
    file_info.sort(key=lambda x: x['timestep'])
    timesteps = [info['timestep'] for info in file_info]

    print(f"  Timestep range: [{min(timesteps):.2f}, {max(timesteps):.2f}]")

    selected_indices = []

    if strategy == "spread":
        # Select files to maximize timestep coverage
        # Always include first and last
        selected_indices = [0, len(file_info) - 1]

        # For remaining slots, select files that fill gaps
        remaining = max_rows - 2
        for _ in range(remaining):
            # Find the largest gap between consecutive selected timesteps
            max_gap = 0
            gap_idx = 0
            for i in range(len(selected_indices)):
                start_idx = selected_indices[i]
                end_idx = selected_indices[(i + 1) % len(selected_indices)]

                if end_idx > start_idx:
                    gap_size = file_info[end_idx]['timestep'] - file_info[start_idx]['timestep']
                else:
                    continue  # Skip wrap-around

                if gap_size > max_gap:
                    max_gap = gap_size
                    # Select a file in the middle of this gap
                    mid_idx = (start_idx + end_idx) // 2
                    gap_idx = mid_idx

            if gap_idx not in selected_indices:
                selected_indices.append(gap_idx)
            else:
                # Fallback: select first unselected file
                for i in range(len(file_info)):
                    if i not in selected_indices:
                        selected_indices.append(i)
                        break

        selected_indices.sort()

    elif strategy == "uniform":
        # Select uniformly spaced timesteps
        step = (len(file_info) - 1) / (max_rows - 1)
        for i in range(max_rows):
            idx = int(round(i * step))
            if idx not in selected_indices:
                selected_indices.append(idx)
        selected_indices = sorted(set(selected_indices))

    elif strategy == "last":
        # Select the last N files
        selected_indices = list(range(len(file_info) - max_rows, len(file_info)))

    # Get selected files
    selected_files = [file_info[i]['path'] for i in sorted(selected_indices)]
    selected_timesteps = [file_info[i]['timestep'] for i in sorted(selected_indices)]

    print(f"  Selected {len(selected_files)} files with timesteps: {[f'{t:.2f}' for t in selected_timesteps]}")
    print()

    return selected_files


def create_comparison_from_pkl_files(pkl_files, output_dir, device="cuda", max_rows=8,
                                       pipe=None, strategy="spread", cached_data=None):
    """
    Create comparison plot from multiple pkl files.

    Each pkl file represents a different timestep.

    Args:
        pkl_files: List of pkl file paths
        output_dir: Directory to save comparison plot
        device: Device to use for VAE decoding
        max_rows: Maximum number of rows in the comparison grid
        pipe: Existing pipeline (optional, reused)
        strategy: Timestep selection strategy ('spread', 'uniform', 'last')
        cached_data: Dictionary of cached comparison images {pkl_path: images_dict}
    """
    if cached_data is None:
        cached_data = {}

    # Select files based on strategy
    selected_files = select_pkl_files_for_comparison(pkl_files, max_rows, strategy)

    data_by_timestep = []
    data_types = [
        "mask_latents_original",
        "mask_latents_noisy",
        "mask_latent_pred",
        "training_target_mask",
        "mask_pred"
    ]

    # Process each pkl file
    for i, pkl_file in enumerate(selected_files, 1):
        pkl_basename = os.path.basename(pkl_file)
        print(f"Processing file {i}/{len(selected_files)} for comparison: {pkl_basename}")
        print("-" * 60)

        # Check if we have cached data
        if pkl_file in cached_data:
            print(f"  Using cached images for {pkl_basename}")
            data = cached_data[pkl_file]['data']
            images = cached_data[pkl_file]['images']
            step = data['step']
            timestep = data['timestep']
            print(f"  Training step: {step}")
            print(f"  Timestep: {timestep.item():.2f}")
        else:
            # Load and decode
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
    parser.add_argument(
        "--compare_only",
        action="store_true",
        help="Fast mode: only generate comparison grid, skip individual frame saving"
    )
    parser.add_argument(
        "--timestep_selection",
        type=str,
        default="spread",
        choices=["spread", "uniform", "last"],
        help="Strategy for selecting timesteps for comparison: 'spread' (maximize coverage, default), 'uniform' (evenly spaced), 'last' (last N files)"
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

    pipe = None
    cached_data = {}  # Store decoded images for comparison

    if args.compare_only:
        # Fast mode: only generate comparison plot
        print("Compare-only mode: skipping individual frame saving")
        print("-" * 60)
        print("Loading VAE decoder...")
        # Use default Wan2.1-T2V-1.3B model configs
        model_configs = [
            ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="Wan2.1_VAE.pth"),
        ]
        # Create pipeline with VAE only
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=args.device,
            model_configs=model_configs,
        )
        print(f"VAE loaded successfully on {args.device}")
        print()
        print("Generating comparison plot with timestep selection strategy: {}".format(args.timestep_selection))
        print("  - Rows: different timesteps (max {} rows)".format(args.max_rows))
        print("  - Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]")
        print("  - Each cell: first frame visualization")
        print()
        create_comparison_from_pkl_files(
            pkl_files=pkl_files,
            output_dir=args.output_dir,
            device=args.device,
            max_rows=args.max_rows,
            pipe=pipe,
            strategy=args.timestep_selection,
            cached_data=cached_data
        )
    else:
        # Phase 1: Decode and save frames for all pkl files
        print("Phase 1: Saving individual frame visualizations")
        print("-" * 60)
        print()
        for i, pkl_file in enumerate(pkl_files, 1):
            print(f"Processing file {i}/{len(pkl_files)}: {os.path.basename(pkl_file)}")
            print("-" * 60)

            # Check if this file will be used for comparison
            selected_files = select_pkl_files_for_comparison(pkl_files, args.max_rows, args.timestep_selection)
            decode_for_comparison = pkl_file in selected_files

            pipe, data, comparison_images = visualize_training_data(
                pkl_path=pkl_file,
                output_dir=args.output_dir,
                frame_interval=args.frame_interval,
                device=args.device,
                pipe=pipe,
                decode_for_comparison=decode_for_comparison
            )

            # Cache comparison images if decoded
            if decode_for_comparison and comparison_images is not None:
                cached_data[pkl_file] = {
                    'data': data,
                    'images': comparison_images
                }
                print(f"Cached comparison images for {os.path.basename(pkl_file)}")
                print()

        # Phase 2: Create comparison plot
        print()
        print("=" * 60)
        print("Phase 2: Creating comparison grid plot")
        print("-" * 60)
        print("Creating comparison plot grid:")
        print("  - Rows: different timesteps (max {} rows)".format(args.max_rows))
        print("  - Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]")
        print("  - Each cell: first frame visualization")
        print("  - Using cached images where available")
        print()
        create_comparison_from_pkl_files(
            pkl_files=pkl_files,
            output_dir=args.output_dir,
            device=args.device,
            max_rows=args.max_rows,
            pipe=pipe,
            strategy=args.timestep_selection,
            cached_data=cached_data
        )

    print()
    print("=" * 60)
    print(f"All {len(pkl_files)} file(s) processed successfully!")
    print(f"Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
