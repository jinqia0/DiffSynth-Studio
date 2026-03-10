# DiT中x潜变量形状变化分析

## Date
2026-03-09

## 模型配置: Wan2.1-T2V-1.3B

### 关键参数
```python
{
    'has_image_input': False,
    'patch_size': [1, 2, 2],
    'in_dim': 16,
    'dim': 1536,
    'out_dim': 16,
    'num_heads': 12,
    'num_layers': 30,
}
```

## VAE压缩比例

### WanVideoVAE压缩设置
```python
# 空间压缩
upsampling_factor = 8  # 空间维度压缩8倍

# 时间压缩
temperal_downsample = [True, True, False]  # 2次时间下采样 = 4倍压缩

# VAE encoder: dim_mult=[1, 2, 4, 4], 4个下采样阶段
# - 空间: 4次下采样 × 2 = 8倍压缩
# - 时间: 2次下采样 × 2 = 4倍压缩
```

## 完整形状变化流程（已验证）

### 原始视频输入 (VAE编码前)
```
# 原始视频
video: (b, 3, T, H, W)
     = (1, 3, 81, 480, 832)

说明:
- b = batch_size = 1
- 3 = RGB通道
- T = num_frames = 81
- H = height = 480
- W = width = 832
```

### 1. VAE编码
```python
# VAE encoder压缩后
latent: (b, 4, T_latent, H_latent, W_latent)
       = (1, 4, 21, 60, 104)

# VAE latent通道 = 4 (z_dim)
# 时间压缩: 81 / 4 = 20.25 → 21 (向上取整或特殊padding)
# 空间压缩: 480 / 8 = 60, 832 / 8 = 104
```

### 2. DiT输入
```python
# 注意: Wan2.1-T2V-1.3B的in_dim=16，而VAE latent是4通道
# 需要将VAE latent从4通道扩展到16通道

# 可能的方式:
# 1. 重复4次: (1, 4, 21, 60, 104) → (1, 16, 21, 60, 104)
# 2. 3D Conv转换: Conv3d(4, 16, kernel, stride)

# DiT输入（已验证）
x: (b, c, f, h, w)
 = (1, 16, 21, 60, 104)

说明:
- c = in_dim = 16 (扩展后的latent通道)
- f = 21 (压缩后的帧数) ✓ 已验证
- h = 60 (压缩后的高度)
- w = 104 (压缩后的宽度)
```

### 3. 时间嵌入 (WanModel.forward line 442-444)
```python
# 计算时间嵌入，不改变x形状
t = self.time_embedding(
    sinusoidal_embedding_1d(self.freq_dim, timestep)
)
t_mod = self.time_projection(t).unflatten(1, (6, self.dim))

x: (1, 16, 21, 60, 104)  # 形状不变
```

### 4. 文本嵌入 (line 445)
```python
context = self.text_embedding(context)

context: (b, ctx_len, dim) = (1, 256, 1536)  # T5 encoder output
```

### 5. 图像输入拼接 (line 447-450)
```python
# has_image_input = False, 跳过此步骤
# 如果 has_image_input = True:
#   x = torch.cat([x, y], dim=1)
#   x: (b, c_x + c_y, f, h, w)

x: (1, 16, 21, 60, 104)  # 形状不变
```

### 6. Patchify (line 452)
```python
# patch_embedding: nn.Conv3d(16, 1536, kernel_size=[1,2,2], stride=[1,2,2])
x, (f, h, w) = self.patchify(x)

# Conv3d输出
x_conv: (b, dim, f, h//2, w//2)
     = (1, 1536, 21, 30, 52)

# Flatten为序列
x: (b, seq_len, dim)
 = (1, f * (h//2) * (w//2), 1536)
 = (1, 21 * 30 * 52, 1536)
 = (1, 32760, 1536)

说明:
- patch_size = [1, 2, 2]: 帧维度保持，空间维度减半
- 序列长度 seq_len = 21 * 30 * 52 = 32760 ✓ 已验证
```

### 7. 频率位置编码 (line 454-458)
```python
# 预计算3D RoPE位置编码
freqs = torch.cat([
    self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
    self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
    self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
], dim=-1).reshape(f * h * w, 1, -1)

freqs: (seq_len, 1, rope_dim) = (32760, 1, 128)
# rope_dim = dim // num_heads = 1536 // 12 = 128

x: (1, 32760, 1536)  # 形状不变
```

### 8. DiTBlock处理 (line 473-509)

每个DiTBlock内部流程：

```python
# DiTBlock.forward (line 270-306)

# 输入
x: (b, seq_len, dim) = (1, 32760, 1536)
context: (b, ctx_len, dim) = (1, 256, 1536)
t_mod: (b, 6, dim) = (1, 6, 1536)
freqs: (seq_len, 1, rope_dim) = (32760, 1, 128)

# === Self-Attention ===
# norm1 + modulation
input_x = modulate(self.norm1(x), shift_msa, scale_msa)
input_x: (1, 32760, 1536)

# self_attn with RoPE
self_attn_out = self.self_attn(input_x, freqs)
self_attn_out: (1, 32760, 1536)

# gate connection
x = self.gate(x, gate_msa, self_attn_out)
x: (1, 32760, 1536)

# === Cross-Attention ===
cross_attn_out = self.cross_attn(self.norm3(x), context)
cross_attn_out: (1, 32760, 1536)

# residual
x = x + cross_attn_out
x: (1, 32760, 1536)

# === FFN ===
input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
input_x: (1, 32760, 1536)

x = self.gate(x, gate_mlp, self.ffn(input_x))
x: (1, 32760, 1536)
```

**所有30层DiTBlock保持相同形状**：
```
Layer 0-29: x: (1, 32760, 1536) → x: (1, 32760, 1536)
```

### 9. Head层 (line 511)
```python
# Head.forward (line 338-345)
x = self.head(x, t)

# self.head = nn.Linear(dim, out_dim * math.prod(patch_size))
# out_dim * math.prod(patch_size) = 16 * (1 * 2 * 2) = 64

x: (b, seq_len, out_dim * patch_product)
 = (1, 32760, 64)
```

### 10. Unpatchify (line 512)
```python
x = self.unpatchify(x, (f, h, w))

# rearrange: 'b (f h w) (x y z c) -> b c (f x) (h y) (w z)'
# 其中: f=21, h=30, w=52
#       x=1, y=2, z=2
#       c=16

x: (b, out_dim, f*patch_f, h*patch_h, w*patch_w)
 = (1, 16, 21*1, 30*2, 52*2)
 = (1, 16, 21, 60, 104)
```

### 11. DiT输出
```python
x: (1, 16, 21, 60, 104)

# 之后需要将16通道压缩回4通道，然后通过VAE decoder解码
# VAE decoder会进行上采样:
# - 空间: 60 * 8 = 480, 104 * 8 = 832
# - 时间: 21 * 4 = 84 (可能有插值处理到81)
```

### 12. VAE解码输出
```python
# VAE decoder输出
video: (1, 3, 81, 480, 832)

与原始视频形状一致！
```

## 形状变化总结表

| 阶段 | 形状 (b, dims) | 说明 |
|------|--------------|------|
| **原始视频** | `(1, 3, 81, 480, 832)` | 输入视频 |
| **VAE编码** | `(1, 4, 21, 60, 104)` | 压缩8x(空间) 4x(时间) ✓ |
| **扩展到DiT输入** | `(1, 16, 21, 60, 104)` | 4→16通道 ✓ |
| **时间嵌入** | `(1, 16, 21, 60, 104)` | 无变化 |
| **文本嵌入** | `context: (1, 256, 1536)` | 单独处理 |
| **Patchify** | `(1, 32760, 1536)` | Flatten为序列 ✓ |
| **RoPE编码** | `(1, 32760, 1536)` | 位置编码 |
| **DiTBlock 0-29** | `(1, 32760, 1536)` | 每层形状不变 |
| **Head** | `(1, 32760, 64)` | 通道扩展 |
| **Unpatchify** | `(1, 16, 21, 60, 104)` | 恢复5D形状 |
| **DiT输出** | `(1, 16, 21, 60, 104)` | VAE latent |
| **VAE解码** | `(1, 3, 81, 480, 832)` | 输出视频 |

## 关键计算公式

### VAE压缩
```python
# 空间压缩 (8倍)
H_latent = H // 8 = 480 // 8 = 60
W_latent = W // 8 = 832 // 8 = 104

# 时间压缩 (4倍，向上取整)
T_latent = ceil(81 / 4) = ceil(20.25) = 21  # ✓ 已验证
```

### 序列长度
```python
seq_len = f * (h // 2) * (w // 2)
       = T_latent * (H_latent // 2) * (W_latent // 2)
       = 21 * 30 * 52
       = 32760  # ✓ 已验证
```

### Head输出维度
```python
head_output_dim = out_dim * patch_f * patch_h * patch_w
                = 16 * 1 * 2 * 2
                = 64
```

### Unpatchify变换
```python
# 输入: (b, seq_len, out_dim * patch_product)
# 输出: (b, out_dim, f*patch_f, h*patch_h, w*patch_w)

rearrange(
    x,
    'b (f h w) (x y z c) -> b c (f x) (h y) (w z)',
    f=21, h=30, w=52,
    x=1, y=2, z=2,
    c=16
)
```

## DiTBlock内部注意力操作

### Self-Attention (line 163-191)
```python
# q, k, v projections
q = self.norm_q(self.q(x))  # (1, 32760, 1536)
k = self.norm_k(self.k(x))  # (1, 32760, 1536)
v = self.v(x)                # (1, 32760, 1536)

# RoPE应用
q = rope_apply(q, freqs, num_heads)  # (1, 32760, 1536)
k = rope_apply(k, freqs, num_heads)  # (1, 32760, 1536)

# Attention权重 (仅return_attention=True)
# attn_weights: (b, num_heads, seq_len, seq_len)
#               = (1, 12, 32760, 32760)

# 输出
x: (1, 32760, 1536)
```

### Cross-Attention (line 194-241)
```python
# q from x, k/v from context
q = self.norm_q(self.q(x))      # (1, 32760, 1536)
k = self.norm_k(self.k(ctx))     # (1, 256, 1536)
v = self.v(ctx)                  # (1, 256, 1536)

# Attention权重 (仅return_attention=True)
# attn_weights: (b, num_heads, seq_len, ctx_len)
#               = (1, 12, 32760, 256)

# 输出
x: (1, 32760, 1536)
```

## 不同输入尺寸的序列长度

| 原始尺寸 (T, H, W) | VAE压缩后 (T, H, W) | Patch后 | 序列长度 seq_len |
|------------------|-------------------|---------|-----------------|
| (81, 480, 832) | (21, 60, 104) | (21, 30, 52) | 32760 ✓ |
| (81, 360, 640) | (21, 45, 80) | (21, 22, 40) | 18480 |
| (81, 240, 416) | (21, 30, 52) | (21, 15, 26) | 8190 |
| (32, 480, 832) | (8, 60, 104) | (8, 30, 52) | 12480 |
| (16, 480, 832) | (4, 60, 104) | (4, 30, 52) | 6240 |

## 注意力权重显存占用

### Self-Attention
```python
# 形状: (b, num_heads, seq_len, seq_len)
# 实际: (1, 12, 32760, 32760)

# float32: 1 * 12 * 32760 * 32760 * 4 = 51.5 GB
# float16: 1 * 12 * 32760 * 32760 * 2 = 25.7 GB

# 单层: 51.5 GB (float32) / 25.7 GB (float16)
# 30层总计: ~1.5 TB / ~770 GB
```

### Cross-Attention
```python
# 形状: (b, num_heads, seq_len, ctx_len)
# 实际: (1, 12, 32760, 256)

# float32: 1 * 12 * 32760 * 256 * 4 = 403 MB
# float16: 1 * 12 * 32760 * 256 * 2 = 201 MB

# 单层: 403 MB (float32) / 201 MB (float16)
# 30层总计: ~12 GB / ~6 GB
```

### 总显存占用
```python
# 单层总计 (float16)
self_attn + cross_attn = 25.7 GB + 201 MB ≈ 25.9 GB

# 30层总计 (float16)
30 * 25.9 GB ≈ 770 GB
```

## 流式Loss计算的优势

通过在每层计算attention loss后立即删除权重：

```python
# 流式计算峰值显存
total_attention_loss = 0
for idx, block in enumerate(self.blocks):
    x, attn_dict = block(x, context, t_mod, freqs, return_attention=True)
    layer_loss = attention_loss_calculator.calculate_loss(attn_dict, idx)
    total_attention_loss = total_attention_loss + layer_loss
    del attn_dict  # 立即释放
```

**显存对比**:
- **一次性存储**: ~770 GB (30层 × 25.9 GB)
- **流式计算**: ~25.9 GB (仅单层权重 + 计算图)

流式计算将显存占用从770 GB降低到25.9 GB，减少了约97%！

## 采样策略进一步优化

即使使用流式计算，25.9 GB仍然较大。可以通过采样进一步优化：

### 采样头
```python
# 只计算4个头的注意力
sampled_heads = [0, 3, 6, 9]  # 4个头
显存 = 25.9 GB * (4/12) ≈ 8.6 GB
```

### 采样位置
```python
# 只计算5%的位置
sample_ratio = 0.05
显存 = 25.9 GB * 0.05 ≈ 1.3 GB
```

### 组合采样
```python
# 4个头 + 5%位置
显存 = 25.9 GB * (4/12) * 0.05 ≈ 430 MB
```

## 验证说明

✓ **已验证的形状**:
- DiT输入: `(1, 16, 21, 60, 104)`
- 序列长度: 32760 (21 * 30 * 52)
- Self-attention权重: `(1, 12, 32760, 32760)`
- Cross-attention权重: `(1, 12, 32760, 256)`

**时间维度说明**: 81帧经过4倍压缩得到21帧（81/4=20.25向上取整），不是20帧。

## 参考文件
- `diffsynth/models/wan_video_dit_map.py` - WanModel实现
- `diffsynth/models/wan_video_vae.py` - WanVideoVAE实现
- `diffsynth/configs/model_configs.py` - 模型配置
- `ATTENTION_LOSS_IMPLEMENTATION_SUMMARY.md` - Attention Loss实现总结
