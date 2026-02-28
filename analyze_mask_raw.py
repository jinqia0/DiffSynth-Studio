import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# 读取文件
mask_raw = np.load('mask_output_raw.npy')

print(f"=== Mask Output Raw Analysis ===")
print(f"Shape: {mask_raw.shape}")
print(f"Dimensions: (channels={mask_raw.shape[0]}, frames={mask_raw.shape[1]}, height={mask_raw.shape[2]}, width={mask_raw.shape[3]})")
print(f"Dtype: {mask_raw.dtype}")
print(f"Value range: [{mask_raw.min():.4f}, {mask_raw.max():.4f}]")
print(f"Mean: {mask_raw.mean():.4f}, Std: {mask_raw.std():.4f}")
print(f"Unique values: {len(np.unique(mask_raw))}")

# 按通道分析
for ch in range(mask_raw.shape[0]):
    channel_data = mask_raw[ch]
    print(f"\n--- Channel {ch} ---")
    print(f"  Mean: {channel_data.mean():.4f}, Std: {channel_data.std():.4f}")
    print(f"  Min: {channel_data.min():.4f}, Max: {channel_data.max():.4f}")
    # 统计正值和负值
    positive = (channel_data > 0).sum()
    negative = (channel_data <= 0).sum()
    print(f"  Positive pixels: {positive} ({positive/channel_data.size*100:.2f}%)")
    print(f"  Negative pixels: {negative} ({negative/channel_data.size*100:.2f}%)")

# 创建可视化
fig = plt.figure(figsize=(20, 16))
gs = GridSpec(3, 4, figure=fig, hspace=0.3, wspace=0.3)

fig.suptitle('Mask Output Raw Analysis\nShape: (3, 65, 480, 832), Range: [-1, 1]',
             fontsize=16, fontweight='bold')

# 为每个通道显示关键帧
key_frames = [0, 16, 32, 48]  # 帧索引 (4列)
for ch in range(3):
    for idx, frame_idx in enumerate(key_frames):
        if frame_idx < mask_raw.shape[1]:
            ax = fig.add_subplot(gs[ch, idx])
            img = mask_raw[ch, frame_idx]
            # 使用 diverging colormap 显示正负值
            im = ax.imshow(img, cmap='RdBu_r', vmin=-1, vmax=1)
            ax.set_title(f'Ch{ch} Frame {frame_idx}', fontsize=10)
            ax.axis('off')

# 添加 colorbar
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])
fig.colorbar(im, cax=cbar_ax, label='Value (-1 to 1)')

plt.savefig('mask_raw_analysis.png', dpi=100, bbox_inches='tight')
print(f"\n[Saved] mask_raw_analysis.png")

# 创建时间序列图 - 各通道平均值随时间变化
fig2, axes = plt.subplots(1, 3, figsize=(18, 4))
for ch in range(3):
    channel_means = mask_raw[ch].mean(axis=(1, 2))  # 对每个帧求空间均值
    channel_stds = mask_raw[ch].std(axis=(1, 2))      # 对每个帧求空间标准差

    ax = axes[ch]
    frames = range(mask_raw.shape[1])
    ax.plot(frames, channel_means, 'b-', label='Mean', linewidth=1)
    ax.fill_between(frames, channel_means - channel_stds, channel_means + channel_stds,
                    alpha=0.3, label='±1 Std')
    ax.set_xlabel('Frame')
    ax.set_ylabel('Value')
    ax.set_title(f'Channel {ch} - Mean Value Over Time')
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.axhline(y=0, color='k', linestyle='--', alpha=0.5, linewidth=0.5)

plt.tight_layout()
plt.savefig('mask_raw_timeseries.png', dpi=100)
print(f"[Saved] mask_raw_timeseries.png")

# 创建直方图
fig3, axes = plt.subplots(1, 3, figsize=(18, 4))
for ch in range(3):
    ax = axes[ch]
    ax.hist(mask_raw[ch].flatten(), bins=100, range=(-1, 1), alpha=0.7, edgecolor='black')
    ax.set_xlabel('Value')
    ax.set_ylabel('Count')
    ax.set_title(f'Channel {ch} - Value Distribution')
    ax.grid(True, alpha=0.3)
    ax.axvline(x=0, color='r', linestyle='--', linewidth=1, label='Zero')
    ax.legend()

plt.tight_layout()
plt.savefig('mask_raw_histogram.png', dpi=100)
print(f"[Saved] mask_raw_histogram.png")

# 检查归一化后的版本（如果存在）
try:
    mask_norm = np.load('mask_output_normalized.npy')
    fig4, axes = plt.subplots(1, 3, figsize=(18, 4))
    for ch in range(3):
        ax = axes[ch]
        for frame_idx in [0, 32, 64]:
            if frame_idx < mask_norm.shape[1]:
                img = mask_norm[ch, frame_idx]
                ax.hist(img.flatten(), bins=50, alpha=0.5, label=f'Frame {frame_idx}')
        ax.set_xlabel('Value')
        ax.set_ylabel('Count')
        ax.set_title(f'Channel {ch} - Normalized Distribution')
        ax.grid(True, alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.savefig('mask_normalized_histogram.png', dpi=100)
    print(f"[Saved] mask_normalized_histogram.png")
except FileNotFoundError:
    print("\n[Info] mask_output_normalized.npy not found")

print("\n=== Analysis Complete ===")
