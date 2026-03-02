#!/usr/bin/env python3
"""
Create comparison plot from existing visualization output.

This script loads PNG images from visualization output directory
and creates a comparison grid plot without re-decoding the data.

Naming Convention Support:
- Old: training_data_step_0, training_data_step_1, ...
- New: training_data_step_999.0, training_data_step_857.5, ...

The script automatically detects the naming convention and extracts
timestep values from directory names (new) or original pkl files (old).

Unified directory structure:
    intermediate_results/
        {experiment_name}/
            saved_data/      # pkl files
            visualization/   # visualization output (input for this script)

Output Layout:
- Rows: different timesteps
- Columns: [mask_latents_original, mask_latents_noisy, mask_latent_pred, training_target_mask, mask_pred]

Usage:
    # Basic usage with new unified structure (recommended)
    python create_comparison_from_output.py --input_dir intermediate_results/training_lora_2/visualization

    # With custom output file
    python create_comparison_from_output.py --input_dir intermediate_results/training_lora_2/visualization --output comparison.png

    # With custom max rows
    python create_comparison_from_output.py --input_dir intermediate_results/training_lora_2/visualization --max_rows 5

    # Backward compatible with old structure
    python create_comparison_from_output.py --input_dir visualization_output
"""

import argparse
import os
import re

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import torch
from PIL import Image

matplotlib.use('Agg')  # Use non-interactive backend


def load_image_from_path(image_path):
    """Load PIL Image from path."""
    if os.path.exists(image_path):
        return Image.open(image_path)
    return None


def parse_timestep_from_pkl(pkl_dir, saved_data_dir="saved_training_data"):
    """
    Parse timestep from directory name or original pkl file.

    The new naming convention uses timestep value directly in directory name:
    training_data_step_999.0

    Args:
        pkl_dir: Path to the training_data_step_X directory
        saved_data_dir: Path to saved_training_data directory
    Returns:
        Timestep value or None if not found
    """
    # First, try to extract timestep from directory name (new naming convention)
    step_match = re.search(r'training_data_step_([\d.]+)', pkl_dir)
    if step_match:
        timestep_str = step_match.group(1)
        try:
            timestep_val = float(timestep_str)
            # Return as tensor to be consistent with the original format
            return torch.tensor([timestep_val])
        except ValueError:
            pass

    # Fallback: try to read from original pkl file (old naming convention)
    if step_match:
        step_num = int(step_match.group(1))
        # Support both old and new directory structures
        # Try unified structure first: intermediate_results/{experiment_name}/saved_data
        parent_dir = os.path.dirname(pkl_dir)
        grandparent_dir = os.path.dirname(parent_dir)
        if grandparent_dir:
            grandparent_name = os.path.basename(grandparent_dir)
            if grandparent_name == "intermediate_results":
                # New unified structure: intermediate_results/{experiment_name}/saved_data
                pkl_path = os.path.join(parent_dir, f"training_data_step_{timestep_str}.pkl")
            else:
                # Old structure: saved_training_data
                pkl_path = os.path.join(saved_data_dir, f"training_data_step_{step_num}.pkl")
        else:
            pkl_path = os.path.join(saved_data_dir, f"training_data_step_{step_num}.pkl")

        if os.path.exists(pkl_path):
            import pickle
            with open(pkl_path, "rb") as f:
                data = pickle.load(f)
                return data.get('timestep', None)
    return None


def create_comparison_from_output(input_dir, output_path="comparison_grid.png", max_rows=8):
    """
    Create comparison plot from existing visualization output.

    Args:
        input_dir: Path to visualization_output directory
        output_path: Path to save comparison plot
        max_rows: Maximum number of rows in the comparison grid
    """
    print(f"Reading from: {input_dir}")
    print()

    # Column titles
    column_titles = [
        "mask_latents_original",
        "mask_latents_noisy",
        "mask_latent_pred",
        "training_target_mask",
        "mask_pred"
    ]

    # Find all training_data_step_X directories
    step_dirs = sorted([
        d for d in os.listdir(input_dir)
        if os.path.isdir(os.path.join(input_dir, d)) and d.startswith("training_data_step_")
    ], key=lambda x: float(re.search(r'step_([\d.]+)', x).group(1)))

    if not step_dirs:
        print("Error: No training_data_step_X directories found")
        return

    print(f"Found {len(step_dirs)} step directories")
    if len(step_dirs) > max_rows:
        print(f"Warning: Found {len(step_dirs)} directories, but limiting to {max_rows} rows")
        step_dirs = step_dirs[-max_rows:]
        print(f"Using last {len(step_dirs)} directories")
    print()

    # Collect data for each step
    data_by_step = []
    for step_dir in step_dirs:
        step_path = os.path.join(input_dir, step_dir)
        step_match = re.search(r'step_([\d.]+)', step_dir)
        step_str = step_match.group(1)
        # Try to use timestep as step identifier for new naming convention
        try:
            step_num = float(step_str)
        except ValueError:
            step_num = int(step_str)

        print(f"Processing {step_dir}...")

        # Try to get timestep from original pkl
        timestep = parse_timestep_from_pkl(step_path)
        timestep_val = timestep.item() if timestep is not None else None

        # Load first frame for each data type
        images = {}
        for data_type in column_titles:
            frame_path = os.path.join(step_path, data_type, "frame_0000.png")
            img = load_image_from_path(frame_path)
            if img is not None:
                images[data_type] = img
            else:
                print(f"  Warning: {frame_path} not found")

        if images:
            data_by_step.append({
                'step': step_num,
                'timestep': timestep_val,
                'images': images
            })
        print()

    if not data_by_step:
        print("Error: No valid data found")
        return

    # Sort by timestep if available, otherwise by step number
    if data_by_step[0]['timestep'] is not None:
        data_by_step.sort(key=lambda x: x['timestep'])
    else:
        data_by_step.sort(key=lambda x: x['step'])

    # Create comparison plot
    num_rows = len(data_by_step)
    num_cols = len(column_titles)

    fig, axes = plt.subplots(num_rows, num_cols, figsize=(20, num_rows * 3.5))
    fig.suptitle("Training Data Comparison by Timestep", fontsize=16, fontweight='bold')

    # Handle single row case
    if num_rows == 1:
        axes = axes.reshape(1, -1)

    # Set column titles
    for col, title in enumerate(column_titles):
        axes[0, col].set_title(title, fontsize=12, fontweight='bold', pad=10)

    # Fill in the grid
    for row_idx, data in enumerate(data_by_step):
        step = data['step']
        timestep = data['timestep']

        # Set row label
        if timestep is not None:
            label = f"Step {step}\nT={timestep:.1f}"
        else:
            label = f"Step {step}"

        axes[row_idx, 0].set_ylabel(
            label,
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
            else:
                axes[row_idx, col_idx].text(0.5, 0.5, "N/A", ha='center', va='center', transform=axes[row_idx, col_idx].transAxes)
            axes[row_idx, col_idx].axis('off')

        # Add step/timestep text annotation on the first image for better visibility
        if 'mask_latents_original' in data['images']:
            text_str = f"Step {step}"
            if timestep is not None:
                text_str += f"\nT={timestep:.1f}"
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
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Comparison plot saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Create comparison plot from existing visualization output"
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default="visualization_output",
        help="Path to visualization_output directory (default: visualization_output)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="comparison_grid.png",
        help="Output filename (default: comparison_grid.png)"
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=8,
        help="Maximum number of rows (default: 8)"
    )

    args = parser.parse_args()

    if not os.path.exists(args.input_dir):
        print(f"Error: {args.input_dir} does not exist")
        return

    create_comparison_from_output(
        input_dir=args.input_dir,
        output_path=args.output,
        max_rows=args.max_rows
    )


if __name__ == "__main__":
    main()
