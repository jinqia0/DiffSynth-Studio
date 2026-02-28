#!/usr/bin/env python3
"""
测试 WanMaskModulationModel 的显存打印功能

使用方法:
    python test_memory_profiling.py

功能:
    1. 创建一个小型的 WanMaskModulationModel
    2. 运行一次前向传播，并打印详细的显存使用信息
    3. 展示每个步骤的显存占用情况
"""

import torch
import torch.nn as nn
from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel


def test_memory_profiling():
    """测试显存打印功能"""

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not torch.cuda.is_available():
        print("Warning: CUDA not available, memory profiling will not work")
        return

    print("=" * 120)
    print("Testing WanMaskModulationModel Memory Profiling")
    print("=" * 120)

    # 重置显存统计
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    # 模型配置（小型测试配置）
    config = {
        'dim': 512,              # 隐藏层维度
        'num_heads': 8,          # 注意力头数
        'ffn_dim': 2048,         # FFN维度
        'eps': 1e-6,
        'num_layers': 4,         # DiT层数（减少层数以便快速测试）
        'has_image_input': False,
        'patch_size': (2, 8, 8), # Patch大小 (时间, 高度, 宽度)
    }

    # 输入配置
    batch_size = 1
    channels = 16
    frames = 8
    height = 64
    width = 64
    seq_len = 77  # 文本序列长度

    print(f"\nModel Configuration:")
    print(f"  - Dim: {config['dim']}, Heads: {config['num_heads']}, Layers: {config['num_layers']}")
    print(f"  - FFN Dim: {config['ffn_dim']}, Patch Size: {config['patch_size']}")
    print(f"\nInput Configuration:")
    print(f"  - Batch: {batch_size}, Channels: {channels}")
    print(f"  - Video: {frames}x{height}x{width}")
    print(f"  - Text Seq Len: {seq_len}")

    # 计算patch后的token数量
    pf, ph, pw = config['patch_size']
    f_tokens = frames // pf
    h_tokens = height // ph
    w_tokens = width // pw
    total_tokens = f_tokens * h_tokens * w_tokens
    print(f"  - Patch Grid: {f_tokens}x{h_tokens}x{w_tokens} = {total_tokens} tokens")
    print()

    # 创建模型
    print("Creating model...")
    model = WanMaskModulationModel(**config).to(device)
    model.eval()

    # 准备输入数据
    print("Preparing input data...")
    x = torch.randn(batch_size, channels, frames, height, width, device=device)
    mask = torch.randn(batch_size, 1, frames, height, width, device=device)
    timestep = torch.tensor([500.0], device=device)
    context = torch.randn(batch_size, seq_len, config['dim'], device=device)

    print("\n" + "=" * 120)
    print("Running forward pass with memory profiling...")
    print("=" * 120 + "\n")

    # 运行前向传播（启用显存打印）
    with torch.no_grad():
        output = model(
            x=x,
            mask=mask,
            timestep=timestep,
            context=context,
            verbose_memory=True  # 启用显存打印
        )

    print(f"\nOutput shape: {output.shape}")
    print(f"Expected shape: ({batch_size}, {channels}, {frames}, {height}, {width})")

    # 最终显存统计
    print("\n" + "=" * 120)
    print("Final Memory Statistics:")
    print("=" * 120)
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    print(f"  - Current Allocated: {allocated:.3f} GB")
    print(f"  - Current Reserved:  {reserved:.3f} GB")
    print(f"  - Peak Allocated:    {max_allocated:.3f} GB")
    print("=" * 120)


def test_attention_memory_profiling():
    """单独测试 Attention 层的显存打印"""
    from diffsynth.models.wan_video_dit_mask_modulation import MaskModulationSelfAttention

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not torch.cuda.is_available():
        print("Warning: CUDA not available, memory profiling will not work")
        return

    print("\n" + "=" * 120)
    print("Testing MaskModulationSelfAttention Memory Profiling")
    print("=" * 120)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    # 配置
    dim = 512
    num_heads = 8
    batch_size = 1
    seq_len = 256  # 8*4*8 tokens

    print(f"\nAttention Configuration:")
    print(f"  - Dim: {dim}, Heads: {num_heads}, Head Dim: {dim // num_heads}")
    print(f"  - Batch: {batch_size}, Seq Len: {seq_len}")

    # 创建attention层
    attn = MaskModulationSelfAttention(dim, num_heads).to(device)
    attn.eval()
    attn.verbose_memory = True  # 启用显存打印

    # 准备输入
    x = torch.randn(batch_size, seq_len, dim, device=device)
    freqs = torch.randn(seq_len, 1, dim, device=device)
    timestep = torch.tensor([500.0], device=device)
    mask = torch.randn(batch_size, num_heads, seq_len, seq_len, device=device)

    print("\nRunning attention forward pass...\n")

    with torch.no_grad():
        output, attn_scores = attn(x, freqs, timestep, mask)

    print(f"\nOutput shape: {output.shape}")
    print(f"Attention scores shape: {attn_scores.shape}")

    allocated = torch.cuda.memory_allocated() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    print(f"\nPeak Memory: {max_allocated:.3f} GB")
    print("=" * 120)


if __name__ == "__main__":
    # 测试完整模型的显存打印
    test_memory_profiling()

    # 清理显存
    torch.cuda.empty_cache()

    # 测试单独的Attention层
    test_attention_memory_profiling()
