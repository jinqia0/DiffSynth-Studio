import numpy as np
import matplotlib.pyplot as plt
import os

def visualize_mask_raw(npy_path, output_dir="mask_visualizations"):
    """
    Visualize mask_output_raw.npy file with shape (3, 65, 480, 832)

    Args:
        npy_path: Path to the .npy file
        output_dir: Directory to save visualizations
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Load the data
    data = np.load(npy_path)

    print(f"Data shape: {data.shape}")
    print(f"Data dtype: {data.dtype}")
    print(f"Min: {data.min():.4f}, Max: {data.max():.4f}, Mean: {data.mean():.4f}")
    print(f"Std: {data.std():.4f}")

    # Shape interpretation: (C=3, T=65, H=480, W=832)
    C, T, H, W = data.shape

    # 1. Per-channel statistics
    print("\n=== Channel Statistics ===")
    channel_names = ['Red', 'Green', 'Blue']
    for c in range(C):
        channel_data = data[c]
        print(f"{channel_names[c]} channel: min={channel_data.min():.4f}, max={channel_data.max():.4f}, "
              f"mean={channel_data.mean():.4f}, std={channel_data.std():.4f}")

    # 2. Temporal statistics (across frames)
    print("\n=== Temporal Statistics ===")
    temporal_mean = data.mean(axis=(0, 2, 3))  # Shape: (65,)
    temporal_std = data.std(axis=(0, 2, 3))
    print(f"Frame-wise mean range: [{temporal_mean.min():.4f}, {temporal_mean.max():.4f}]")
    print(f"Frame-wise std range: [{temporal_std.min():.4f}, {temporal_std.max():.4f}]")

    # 3. Visualize first frame (all channels)
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    # RGB combined image
    rgb_img = np.transpose(data[:, 0, :, :], (1, 2, 0))
    axes[0, 0].imshow((rgb_img + 1) / 2)  # Normalize from [-1, 1] to [0, 1]
    axes[0, 0].set_title('First Frame (RGB)', fontsize=14)
    axes[0, 0].axis('off')

    # Red channel
    axes[0, 1].imshow(data[0, 0, :, :], cmap='Reds', vmin=-1, vmax=1)
    axes[0, 1].set_title('First Frame - Red Channel', fontsize=14)
    axes[0, 1].axis('off')

    # Green channel
    axes[1, 0].imshow(data[1, 0, :, :], cmap='Greens', vmin=-1, vmax=1)
    axes[1, 0].set_title('First Frame - Green Channel', fontsize=14)
    axes[1, 0].axis('off')

    # Blue channel
    axes[1, 1].imshow(data[2, 0, :, :], cmap='Blues', vmin=-1, vmax=1)
    axes[1, 1].set_title('First Frame - Blue Channel', fontsize=14)
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_first_frame.png"), dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_dir}/mask_first_frame.png")
    plt.close()

    # 4. Temporal evolution plot (mean values across frames)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))

    # Mean values over time
    axes[0].plot(range(T), temporal_mean, label='Mean', linewidth=2)
    axes[0].fill_between(range(T), temporal_mean - temporal_std, temporal_mean + temporal_std, alpha=0.3, label='Mean ± Std')
    axes[0].set_xlabel('Frame', fontsize=12)
    axes[0].set_ylabel('Value', fontsize=12)
    axes[0].set_title('Temporal Evolution of Mask Values', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Per-channel temporal evolution
    for c in range(C):
        channel_temporal_mean = data[c].mean(axis=(1, 2))
        channel_temporal_std = data[c].std(axis=(1, 2))
        axes[1].plot(range(T), channel_temporal_mean, label=f'{channel_names[c]}', linewidth=2)
        axes[1].fill_between(range(T), channel_temporal_mean - channel_temporal_std,
                           channel_temporal_mean + channel_temporal_std, alpha=0.2)

    axes[1].set_xlabel('Frame', fontsize=12)
    axes[1].set_ylabel('Value', fontsize=12)
    axes[1].set_title('Per-Channel Temporal Evolution', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_temporal_evolution.png"), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir}/mask_temporal_evolution.png")
    plt.close()

    # 5. Spatial distribution heatmap (mean across channels and time)
    spatial_mean = data.mean(axis=(0,))  # Shape: (65, 480, 832)
    spatial_overall_mean = spatial_mean.mean(axis=0)  # Shape: (480, 832)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Overall spatial mean
    im0 = axes[0].imshow(spatial_overall_mean, cmap='RdBu_r', vmin=-1, vmax=1)
    axes[0].set_title('Spatial Distribution (Mean across all frames)', fontsize=14)
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    # Spatial std
    spatial_std = data.std(axis=(0,)).mean(axis=0)
    im1 = axes[1].imshow(spatial_std, cmap='viridis')
    axes[1].set_title('Spatial Standard Deviation', fontsize=14)
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_spatial_distribution.png"), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir}/mask_spatial_distribution.png")
    plt.close()

    # 6. Histograms
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Overall histogram
    axes[0, 0].hist(data.flatten(), bins=100, alpha=0.7, edgecolor='black')
    axes[0, 0].set_xlabel('Value', fontsize=12)
    axes[0, 0].set_ylabel('Count', fontsize=12)
    axes[0, 0].set_title('Overall Value Distribution', fontsize=14)
    axes[0, 0].grid(True, alpha=0.3)

    # Per-channel histograms
    colors = ['red', 'green', 'blue']
    for c in range(C):
        axes[0, 1].hist(data[c].flatten(), bins=100, alpha=0.5, label=channel_names[c], color=colors[c], edgecolor='black')
    axes[0, 1].set_xlabel('Value', fontsize=12)
    axes[0, 1].set_ylabel('Count', fontsize=12)
    axes[0, 1].set_title('Per-Channel Distribution', fontsize=14)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Center pixel temporal histogram
    center_h, center_w = H // 2, W // 2
    center_pixel_values = data[:, :, center_h, center_w].flatten()
    axes[1, 0].hist(center_pixel_values, bins=50, alpha=0.7, edgecolor='black')
    axes[1, 0].set_xlabel('Value', fontsize=12)
    axes[1, 0].set_ylabel('Count', fontsize=12)
    axes[1, 0].set_title(f'Center Pixel ({center_h}, {center_w}) Distribution', fontsize=14)
    axes[1, 0].grid(True, alpha=0.3)

    # Temporal mean histogram
    axes[1, 1].hist(temporal_mean, bins=50, alpha=0.7, edgecolor='black', color='orange')
    axes[1, 1].set_xlabel('Frame Mean Value', fontsize=12)
    axes[1, 1].set_ylabel('Count', fontsize=12)
    axes[1, 1].set_title('Frame-wise Mean Distribution', fontsize=14)
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_histograms.png"), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir}/mask_histograms.png")
    plt.close()

    # 7. Frame grid visualization (sample frames)
    num_samples = min(16, T)
    sample_indices = np.linspace(0, T - 1, num_samples, dtype=int)

    fig, axes = plt.subplots(4, 4, figsize=(14, 14))
    for i, idx in enumerate(sample_indices):
        row = i // 4
        col = i % 4
        frame_img = np.transpose(data[:, idx, :, :], (1, 2, 0))
        axes[row, col].imshow((frame_img + 1) / 2)
        axes[row, col].set_title(f'Frame {idx}', fontsize=10)
        axes[row, col].axis('off')

    plt.suptitle(f'Mask Frame Grid (Sampling {num_samples} of {T} frames)', fontsize=16)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_frames_grid.png"), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir}/mask_frames_grid.png")
    plt.close()

    # 8. RGB histogram 2D
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    red_flat = data[0].flatten()
    green_flat = data[1].flatten()
    blue_flat = data[2].flatten()

    im0 = axes[0].hist2d(red_flat, green_flat, bins=100, cmap='viridis', vmax=np.percentile(np.histogram2d(red_flat, green_flat, bins=100)[0], 99))
    axes[0].set_xlabel('Red', fontsize=12)
    axes[0].set_ylabel('Green', fontsize=12)
    axes[0].set_title('Red vs Green 2D Histogram', fontsize=14)
    plt.colorbar(im0[3], ax=axes[0])

    im1 = axes[1].hist2d(green_flat, blue_flat, bins=100, cmap='viridis', vmax=np.percentile(np.histogram2d(green_flat, blue_flat, bins=100)[0], 99))
    axes[1].set_xlabel('Green', fontsize=12)
    axes[1].set_ylabel('Blue', fontsize=12)
    axes[1].set_title('Green vs Blue 2D Histogram', fontsize=14)
    plt.colorbar(im1[3], ax=axes[1])

    im2 = axes[2].hist2d(red_flat, blue_flat, bins=100, cmap='viridis', vmax=np.percentile(np.histogram2d(red_flat, blue_flat, bins=100)[0], 99))
    axes[2].set_xlabel('Red', fontsize=12)
    axes[2].set_ylabel('Blue', fontsize=12)
    axes[2].set_title('Red vs Blue 2D Histogram', fontsize=14)
    plt.colorbar(im2[3], ax=axes[2])

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "mask_rgb_histogram_2d.png"), dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir}/mask_rgb_histogram_2d.png")
    plt.close()

    print(f"\n=== Visualization Complete ===")
    print(f"All visualizations saved to: {output_dir}/")


if __name__ == "__main__":
    # Default path - modify as needed
    npy_path = "mask_output_raw.npy"

    if not os.path.exists(npy_path):
        print(f"Error: File '{npy_path}' not found!")
        print("Usage: python visualize_mask.py <path_to_npy_file> [output_dir]")
        exit(1)

    output_dir = "mask_visualizations" if len(__import__('sys').argv) < 3 else __import__('sys').argv[2]

    visualize_mask_raw(npy_path, output_dir)
