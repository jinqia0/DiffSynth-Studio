# Mask显存优化分析

## 当前Mask使用情况分析

### 1. Mask数据流

```
原始Mask: (b, 1, F, H, W) - float32
    ↓ [align_mask_to_attention_global]
    ├─ avg_pool3d降采样
    ├─ 展平: (b, s)
    └─ 扩展: (b, n, s, s)  ← 显存爆炸点！
    ↓
传递给每个DiT Block: (b, n, s, s)
    ↓
在Attention中使用:
    ├─ positive_mask = mask >= 0  (bool, b, n, s, s)
    ├─ negative_mask = mask < 0   (bool, b, n, s, s)
    └─ torch.where(positive_mask, ..., torch.where(negative_mask, ...))
```

### 2. 显存占用计算

假设配置:
- batch_size = 1
- num_heads = 16
- 视频: 16帧 × 512×512 分辨率
- patch_size = (2, 8, 8)
- token数量 s = (16/2) × (512/8) × (512/8) = 8 × 64 × 64 = 32,768

**原始mask**: 1 × 1 × 16 × 512 × 512 × 4 bytes = **16 MB**

**对齐后mask**: 1 × 16 × 32768 × 32768 × 4 bytes = **64 GB** ❌

这是显存爆炸的根本原因！

### 3. Mask在计算中的角色分析

查看代码 `wan_video_dit_mask_modulation.py:166-191`:

```python
# 创建正负区域掩码
positive_mask = mask_modulation >= 0  # (b, n, s, s) - 只读操作
negative_mask = mask_modulation < 0   # (b, n, s, s) - 只读操作

# 应用修正
attn_weights = torch.where(
    positive_mask,
    attn_weights + positive_correction,  # 正区域
    torch.where(
        negative_mask,
        attn_weights - negative_correction,  # 负区域
        attn_weights  # 其他情况
    )
)
```

**关键发现**:
1. ✅ mask **不参与梯度计算** (仅用于条件判断)
2. ✅ mask **可以detach()** (已经是只读使用)
3. ❌ mask **不能放CPU** (torch.where需要同设备)
4. ⚠️ mask扩展到 `(b, n, s, s)` 是显存瓶颈

---

## 优化方案

### 方案1: 使用 `.detach()` (最简单，效果有限)

**修改位置**: `align_mask_to_attention_global` 函数

```python
def align_mask_to_attention_global(mask: torch.Tensor, num_heads: int, patch_size: Tuple[int, int, int]) -> torch.Tensor:
    # 立即detach，避免梯度追踪
    mask = mask.detach()

    mask_pooled = F.avg_pool3d(mask, kernel_size=patch_size, stride=patch_size)
    mask_patches = rearrange(mask_pooled, 'b 1 f h w -> b (f h w)').contiguous()

    # 所有扩展操作都不需要梯度
    aligned_mask = mask_patches.unsqueeze(1).unsqueeze(1).expand(-1, 1, s, s)
    aligned_mask = aligned_mask.expand(b, num_heads, s, s).detach()

    return aligned_mask
```

**优点**:
- 简单，一行代码
- 避免梯度图追踪，节省少量显存

**缺点**:
- **节省显存极少** (mask本身不参与反向传播)
- 无法解决 `(b, n, s, s)` 扩展的显存问题

**预期节省**: < 1%

---

### 方案2: 延迟扩展 + 按需广播 (推荐⭐⭐⭐⭐⭐)

**核心思想**: 不预先扩展到 `(b, n, s, s)`，而是保持 `(b, s)` 或 `(b, 1, s, s)`，利用PyTorch的自动广播。

#### 实现方案

**步骤1**: 修改 `align_mask_to_attention_global`

```python
def align_mask_to_attention_global(mask: torch.Tensor, num_heads: int, patch_size: Tuple[int, int, int]) -> torch.Tensor:
    """
    返回紧凑的mask表示 (b, 1, 1, s)，而不是 (b, n, s, s)
    """
    mask = mask.detach()  # 确保不追踪梯度

    # 下采样
    mask_pooled = F.avg_pool3d(mask, kernel_size=patch_size, stride=patch_size)

    # 展平到 (b, s)
    mask_patches = rearrange(mask_pooled, 'b 1 f h w -> b (f h w)').contiguous()

    # 只扩展到 (b, 1, 1, s) - 可以广播到 (b, n, s, s)
    aligned_mask = mask_patches.unsqueeze(1).unsqueeze(1)  # (b, 1, 1, s)

    return aligned_mask
```

**步骤2**: 修改 `MaskModulationSelfAttention.forward`

```python
if self.apply_modulation and mask_modulation is not None:
    # mask_modulation: (b, 1, 1, s) - 紧凑表示
    # attn_weights: (b, n, s, s)

    # ... alpha, treg 计算保持不变 ...

    # 利用广播创建正负区域掩码
    # mask_modulation 会自动广播到 (b, n, s, s)
    positive_mask = mask_modulation >= 0  # 广播后: (b, n, s, s)
    negative_mask = mask_modulation < 0   # 广播后: (b, n, s, s)

    # 后续计算保持不变
    # torch.where 会自动处理广播
```

**显存对比**:

| 配置 | 原方案 | 优化方案 | 节省 |
|------|--------|----------|------|
| s=32768, n=16 | 64 GB | **128 KB** | **99.9998%** |
| s=16384, n=16 | 16 GB | **64 KB** | **99.9996%** |
| s=8192, n=16 | 4 GB | **32 KB** | **99.9992%** |

**优点**:
- ✅ **显存节省巨大** (从GB级降到KB级)
- ✅ 代码改动小 (利用PyTorch广播机制)
- ✅ 计算性能不变 (广播是零开销)
- ✅ 数值结果完全一致

**缺点**:
- 需要修改两处代码

---

### 方案3: 稀疏Mask表示 (适用于稀疏场景)

如果mask中大部分区域是相同值，可以使用稀疏表示:

```python
# 只存储非零位置的索引
mask_indices = torch.nonzero(mask_patches)  # (nnz, 2)
mask_values = mask_patches[mask_indices[:, 0], mask_indices[:, 1]]

# 在attention中重建
sparse_mask = torch.sparse_coo_tensor(
    mask_indices.t(),
    mask_values,
    size=(b, s)
).to_dense()
```

**适用场景**: mask稀疏度 > 90%

**缺点**:
- 代码复杂度高
- 稠密场景性能下降

---

### 方案4: 混合精度Mask (效果中等)

将mask降低到 `float16` 或 `bfloat16`:

```python
aligned_mask = aligned_mask.to(torch.float16)
```

**显存节省**: 50%

**缺点**:
- 仍然无法解决 `(b, n, s, s)` 的维度爆炸
- 可能影响数值精度

---

## 推荐实施方案

### 优先级排序

1. **方案2 (延迟扩展)** ⭐⭐⭐⭐⭐
   - 显存节省: 99.99%+
   - 实施难度: 低
   - 性能影响: 无
   - **强烈推荐立即实施**

2. **方案1 (detach)** ⭐⭐
   - 显存节省: < 1%
   - 实施难度: 极低
   - 可作为补充措施

3. **方案4 (混合精度)** ⭐⭐⭐
   - 显存节省: 50%
   - 可与方案2结合使用

4. **方案3 (稀疏)** ⭐
   - 仅适用于特定场景

---

## 实施步骤

### Step 1: 立即应用方案2

修改两个函数:
1. `align_mask_to_attention_global` - 返回 `(b, 1, 1, s)`
2. `MaskModulationSelfAttention.forward` - 接收 `(b, 1, 1, s)`

### Step 2: 验证正确性

运行测试确保:
- 输出数值一致
- 显存大幅下降
- 性能无下降

### Step 3: 可选优化

在方案2基础上叠加:
- 添加 `.detach()`
- 使用 `torch.float16`

---

## 代码示例

完整的优化实现见: `wan_video_dit_mask_modulation_optimized.py`

---

## 注意事项

### ⚠️ 为什么不能放CPU?

```python
# 错误示例
mask = mask.cpu()  # mask在CPU
attn_weights = ...  # attn_weights在GPU

# torch.where要求所有tensor在同一设备
result = torch.where(mask >= 0, attn_weights + x, attn_weights - y)
# RuntimeError: Expected all tensors to be on the same device
```

### ✅ 为什么detach效果有限?

Mask已经不参与反向传播:
- `torch.where` 的条件分支不产生梯度
- `>= 0` 和 `< 0` 是bool运算，无梯度

所以detach只能节省梯度图的构建开销，无法减少显存占用。

---

## 总结

**当前问题**: Mask扩展到 `(b, n, s, s)` 导致显存爆炸 (可达64GB+)

**根本原因**: 不必要的预先扩展

**最佳方案**: 延迟扩展 + PyTorch自动广播

**预期效果**: 显存从GB级降到KB级，节省 **99.99%+**
