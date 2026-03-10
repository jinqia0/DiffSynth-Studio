#!/usr/bin/env python3
"""
Visualize inference data saved from WanVideoPipelineDualFlow.

This script loads inference data from pkl files and visualizes the tensors
by decoding them using VAE. It performs two tasks:
1. Saves frame-by-frame visualization for each pkl file
2. Creates a comparison grid plot for specific steps (0, 10, 20, 30, 40, 49)

By default, only the comparison steps (0, 10, 20, 30, 40, 49) are visualized.
Use --visualize_all to visualize all denoising steps.

OPTIMIZATIONS:
- Image caching: First frame images are cached during Phase 1 and reused in Phase 2,
  eliminating redundant VAE decoding for the comparison grid.
- Quick compare mode: Use --quick_compare to skip full frame saving and only generate
  the comparison grid. First frames are still saved to first_frames/ directory for preview.
  This is much faster when you only need to compare steps.

Unified directory structure:
    intermediate_results/
        {experiment_name}/
            saved_data/      # Input: pkl files
            visualization/   # Output: visualization results

Auto-detect output directory:
- If input is 'intermediate_results/{experiment_name}/saved_data',
  output defaults to 'intermediate_results/{experiment_name}/visualization'
- If input is 'saved_inference_data_{suffix}' (old structure),
  output defaults to 'visualization_inference_{suffix}'
- Otherwise, output defaults to 'visualization_inference'

Usage:
    # Using new unified structure (recommended)
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data
    # → Output to intermediate_results/inference_loss_0.1/visualization/

    # Process only comparison steps (default)
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data

    # Process all denoising steps
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data --visualize_all

    # Process with custom output directory
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data --output_dir my_output

    # Process a single pkl file
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data/inference_step_0000_timestep_999.0.pkl

    # With custom frame interval
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data --frame_interval 5

    # Quick compare mode: ONLY generate comparison grid, skip saving individual frames (FASTEST)
    # First frames are saved to first_frames/ directory for preview
    python visualize_inference_data.py --pkl_path intermediate_results/inference_loss_0.1/saved_data --quick_compare

Output:
1. Individual frame visualization for each processed pkl file in subdirectories (unless --quick_compare)
   - In quick_compare mode, only first frames are saved to first_frames/ directory
2. Comparison grid plot: comparison_grid.png
   - Rows: steps 0, 10, 20, 30, 40, 49 (if available)
   - Columns: [mask_pred, mask_latents, mask_latent_final]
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


def create_comparison_plot(data_by_step, output_dir, filename="comparison_grid.png", figsize=(24, 10)):
    """
    Create a comparison plot grid.

    Rows: specific steps (0, 10, 20, 30, 40, 49)
    Columns: [mask_pred, mask_latents, mask_latent_final]

    Args:
        data_by_step: List of dicts, each containing:
            - 'step': inference step number
            - 'timestep': timestep value
            - 'images': dict of PIL Images for each data type
        output_dir: Directory to save the plot
        filename: Output filename
        figsize: Figure size (width, height)
    """
    if not data_by_step:
        print("No data to plot")
        return

    # Column titles
    column_titles = [
        "mask_pred",
        "mask_latents",
        "mask_latent_final"
    ]

    # Target steps for comparison
    target_steps = [0, 10, 20, 30, 40, 49]

    # Create a dictionary for quick lookup
    data_dict = {d['step']: d for d in data_by_step}

    # Filter to only include target steps that exist
    rows_data = []
    for target_step in target_steps:
        if target_step in data_dict:
            rows_data.append(data_dict[target_step])

    if not rows_data:
        print("No matching steps found for comparison")
        return

    num_rows = len(rows_data)
    num_cols = len(column_titles)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    fig.suptitle("Inference Data Comparison by Step", fontsize=16, fontweight='bold')

    # Handle single row case
    if num_rows == 1:
        axes = axes.reshape(1, -1)

    # Set column titles
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight='bold', pad=10)

    # Fill in the grid
    for row_idx, data in enumerate(rows_data):
        step = data['step']
        timestep = data['timestep'].item() if hasattr(data['timestep'], 'item') else data['timestep']

        # Set row label (step and timestep) - more prominent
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
        if 'mask_pred' in data['images']:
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


def visualize_inference_data(pkl_path, output_dir="visualization_inference",
                            frame_interval=10, device="cuda", pipe=None, skip_frame_save=False):
    """
    Visualize inference data from a pkl file.

    Args:
        pkl_path: Path to the pkl file containing inference data
        output_dir: Directory to save visualization output
        frame_interval: Save every Nth frame
        device: Device to use for VAE decoding
        pipe: Existing pipeline (optional, reused across multiple files)
        skip_frame_save: If True, skip saving individual frames (quick compare mode)
    Returns:
        Tuple of (pipeline object, data dict, first_frame_images dict)
        first_frame_images: dict of PIL Images for each data type (for comparison)
    """
    print(f"Loading inference data from: {pkl_path}")

    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    print(f"Inference step: {data['step']}")
    print(f"Timestep: {data['timestep'].item() if hasattr(data['timestep'], 'item') else data['timestep']}")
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
        ("mask_pred", data["mask_pred"]),
        ("mask_latents", data["mask_latents"]),
        ("mask_latent_final", data["mask_latent_final"]),
    ]

    # Cache first frame images for comparison (decoded once, reused later)
    first_frame_images = {}

    # For quick compare mode, create a first_frames directory to save preview images
    first_frames_dir = os.path.join(output_dir, "first_frames")
    if skip_frame_save:
        os.makedirs(first_frames_dir, exist_ok=True)

    for data_name, latents in data_types:
        if skip_frame_save:
            # Quick compare mode: only decode first frame, save to first_frames directory
            print(f"Decoding first frame for {data_name}...")
            first_frame_images[data_name] = decode_first_frame(latents, pipe.vae, device)
            # Save the first frame to first_frames directory
            first_frame_path = os.path.join(first_frames_dir, f"{pkl_filename}_{data_name}.png")
            first_frame_images[data_name].save(first_frame_path)
            print(f"  First frame saved to: {first_frame_path}")
            print(f"  First frame cached for comparison")
        else:
            # Normal mode: decode and save all frames at intervals
            decode_and_save(latents, pipe.vae, pkl_output_dir, data_name, frame_interval, device)
            # Also cache the first frame for comparison
            print(f"Decoding first frame for comparison...")
            first_frame_images[data_name] = decode_first_frame(latents, pipe.vae, device)
            print(f"  First frame cached for comparison")
        print()

    if not skip_frame_save:
        print(f"Visualization complete for {pkl_filename}!")
        print(f"Output saved to: {pkl_output_dir}")
        print("=" * 60)
        print()
    else:
        print(f"First frames cached and saved to: {first_frames_dir}")
        print("=" * 60)
        print()

    return pipe, data, first_frame_images


def get_output_dir_from_input(input_path, default_output_dir="visualization_inference"):
    """
    Auto-detect output directory name based on input path suffix.

    New unified structure:
        intermediate_results/{experiment_name}/saved_data/
        → intermediate_results/{experiment_name}/visualization/

    Old structure (backward compatible):
        saved_inference_data_{suffix}/
        → visualization_inference_{suffix}/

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
        # parent_dir could be: intermediate_results/inference_loss_0.1
        parent_dir_name = os.path.basename(parent_dir.rstrip(os.sep))
        base_dir_name = os.path.dirname(parent_dir.rstrip(os.sep))
        if base_dir_name:
            base_dir_name = os.path.basename(base_dir_name)
            if base_dir_name == "intermediate_results":
                # New structure: intermediate_results/{experiment_name}/saved_data
                # Output to: intermediate_results/{experiment_name}/visualization
                return os.path.join(parent_dir, "visualization")

    # Check if directory follows 'saved_inference_data_{suffix}' pattern (old structure)
    pattern = r'^saved_inference_data_(.+)$'
    match = re.match(pattern, dir_name)
    if match:
        suffix = match.group(1)
        return f"visualization_inference_{suffix}"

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


def create_comparison_from_pkl_files(pkl_files, output_dir, device="cuda", target_steps=None, pipe=None, cached_images=None):
    """
    Create comparison plot from multiple pkl files.

    Each pkl file represents a different inference step.

    Args:
        pkl_files: List of pkl file paths
        output_dir: Directory to save comparison plot
        device: Device to use for VAE decoding
        target_steps: List of step numbers to include in comparison (default: [0, 10, 20, 30, 40, 49])
        pipe: Existing pipeline (optional, reused)
        cached_images: Dict mapping step number to dict of pre-decoded first frame images.
                      If provided, these cached images are used instead of re-decoding.
                      Format: {step_num: {'mask_pred': PIL_Image, 'mask_latents': PIL_Image, ...}}
    """
    if target_steps is None:
        target_steps = [0, 10, 20, 30, 40, 49]

    data_types = [
        "mask_pred",
        "mask_latents",
        "mask_latent_final"
    ]

    # Build a dictionary of step -> pkl_file mapping
    step_to_pkl = {}
    for pkl_file in pkl_files:
        # Extract step number from filename
        # Format: inference_step_XXXX_timestep_XXX.X.pkl
        import re
        match = re.search(r'inference_step_(\d+)_timestep', os.path.basename(pkl_file))
        if match:
            step = int(match.group(1))
            step_to_pkl[step] = pkl_file

    # Filter to only include target steps that exist
    available_steps = [s for s in target_steps if s in step_to_pkl]

    if not available_steps:
        print(f"Warning: None of the target steps {target_steps} found in pkl files")
        return

    print(f"Creating comparison for steps: {available_steps}")
    print("=" * 60)
    print()

    data_by_step = []
    steps_needing_decode = []

    # Determine which steps need decoding (not in cache)
    if cached_images:
        for step in available_steps:
            if step in cached_images:
                print(f"Using cached images for step {step}")
                pkl_file = step_to_pkl[step]
                with open(pkl_file, "rb") as f:
                    data = pickle.load(f)
                data_by_step.append({
                    'step': step,
                    'timestep': data['timestep'],
                    'images': cached_images[step]
                })
            else:
                steps_needing_decode.append(step)
        print()
    else:
        steps_needing_decode = available_steps

    # Process steps that need decoding
    if steps_needing_decode:
        print(f"Decoding {len(steps_needing_decode)} step(s) not in cache...")
        print()

        for step in steps_needing_decode:
            pkl_file = step_to_pkl[step]
            print(f"Processing step {step}: {os.path.basename(pkl_file)}")
            print("-" * 60)

            with open(pkl_file, "rb") as f:
                data = pickle.load(f)

            step_num = data['step']
            timestep = data['timestep']

            print(f"  Inference step: {step_num}")
            print(f"  Timestep: {timestep.item() if hasattr(timestep, 'item') else timestep}")
            print()

            # Decode first frame for each data type
            images = {}
            for data_type in data_types:
                latents = data[data_type]
                print(f"  Decoding {data_type}...")
                images[data_type] = decode_first_frame(latents, pipe.vae, device)

            data_by_step.append({
                'step': step_num,
                'timestep': timestep,
                'images': images
            })
            print()

    # Sort by step number
    data_by_step.sort(key=lambda x: x['step'])

    # Create comparison plot
    print("Creating comparison plot...")
    create_comparison_plot(
        data_by_step=data_by_step,
        output_dir=output_dir,
        filename="comparison_grid.png"
    )


def filter_pkl_files_by_steps(pkl_files, target_steps):
    """
    Filter pkl files to only include specific steps.

    Args:
        pkl_files: List of pkl file paths
        target_steps: List of step numbers to include
    Returns:
        List of filtered pkl file paths
    """
    import re

    step_to_pkl = {}
    for pkl_file in pkl_files:
        # Extract step number from filename
        # Format: inference_step_XXXX_timestep_XXX.X.pkl
        match = re.search(r'inference_step_(\d+)_timestep', os.path.basename(pkl_file))
        if match:
            step = int(match.group(1))
            step_to_pkl[step] = pkl_file

    # Filter to only include target steps that exist
    filtered_files = []
    for step in sorted(target_steps):
        if step in step_to_pkl:
            filtered_files.append(step_to_pkl[step])

    return filtered_files


def main():
    parser = argparse.ArgumentParser(
        description="Visualize inference data from WanVideoPipelineDualFlow"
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
        help="Directory to save visualization output (default: auto-detected from input path, or 'visualization_inference')"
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
        "--visualize_all",
        action="store_true",
        help="Visualize all denoising steps (default: only visualize comparison steps 0, 10, 20, 30, 40, 49)"
    )
    parser.add_argument(
        "--quick_compare",
        action="store_true",
        help="Quick compare mode: only generate comparison grid and save first frames (much faster than full visualization)."
    )

    args = parser.parse_args()

    # Target steps for comparison
    target_steps = [0, 10, 20, 30, 40, 49]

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
    all_pkl_files = find_pkl_files(args.pkl_path)
    if not all_pkl_files:
        print("Error: No valid pkl files found")
        sys.exit(1)

    print(f"Found {len(all_pkl_files)} pkl file(s) in total")

    # Filter pkl files based on visualize_all flag
    if args.visualize_all:
        pkl_files = all_pkl_files
        print(f"Visualizing all {len(pkl_files)} steps")
    else:
        pkl_files = filter_pkl_files_by_steps(all_pkl_files, target_steps)
        print(f"Visualizing only comparison steps: {target_steps}")
        print(f"Found {len(pkl_files)} matching step(s)")
    print("=" * 60)
    print()

    # Phase 1: Decode and save frames for selected pkl files
    # Cache first frame images for Phase 2 to avoid re-decoding
    cached_first_frame_images = {}  # Maps step number to dict of first frame images

    if pkl_files:
        if args.quick_compare:
            print("Quick Compare Mode: Generating comparison grid with first frame previews")
            print("-" * 60)
            print("Skipping full frame save - first frames will be saved to first_frames/")
            print()
        else:
            print("Phase 1: Saving individual frame visualizations")
            print("-" * 60)
            print()

        pipe = None
        for i, pkl_file in enumerate(pkl_files, 1):
            print(f"Processing file {i}/{len(pkl_files)}: {os.path.basename(pkl_file)}")
            print("-" * 60)
            pipe, data, first_frame_images = visualize_inference_data(
                pkl_path=pkl_file,
                output_dir=args.output_dir,
                frame_interval=args.frame_interval,
                device=args.device,
                pipe=pipe,
                skip_frame_save=args.quick_compare
            )

            # Cache the first frame images for comparison (using the step from data)
            step_num = data['step']
            cached_first_frame_images[step_num] = first_frame_images
            print(f"Cached first frame images for step {step_num}")
            print()

    # Phase 2: Create comparison plot (always uses all available pkl files)
    print()
    print("=" * 60)
    print("Phase 2: Creating comparison grid plot")
    print("-" * 60)
    print("Creating comparison plot grid:")
    print("  - Rows: steps 0, 10, 20, 30, 40, 49 (if available)")
    print("  - Columns: [mask_pred, mask_latents, mask_latent_final]")
    print("  - Each cell: first frame visualization")
    if cached_first_frame_images:
        print(f"  Using cached images for {len(cached_first_frame_images)} step(s) - no re-decoding needed!")
    print()
    create_comparison_from_pkl_files(
        pkl_files=all_pkl_files,
        output_dir=args.output_dir,
        device=args.device,
        target_steps=target_steps,
        pipe=pipe,
        cached_images=cached_first_frame_images
    )

    print()
    print("=" * 60)
    print(f"All {len(pkl_files) if pkl_files else 0} file(s) processed successfully!")
    print(f"Output saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
