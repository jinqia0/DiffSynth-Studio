# FlowMatchSFTLossDualFlow Mask Loss Bug 分析与修复

## 1. 问题概述

在 `diffsynth/diffusion/loss.py` 中的 `FlowMatchSFTLossDualFlow` 函数存在一个严重的 bug：**计算 mask loss 时，模型输入与训练目标之间没有对应关系**。

## 2. 问题代码分析

### 2.1 当前实现（有问题的代码）

**文件位置**: `diffsynth/diffusion/loss.py:5-38`

```python
def FlowMatchSFTLossDualFlow(pipe: BasePipeline, **inputs):
    # ...
    loss = 0.0

    # === Video Loss === ✅ 正确
    noise_video = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise_video, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    if video_pred is not None:
        training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)
        loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
        loss += loss_video

    # === Mask Loss === ❌ 有问题
    if inputs.get("input_mask_latents") is not None:
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        latents_mask = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)  # 计算 latents_mask
        training_target_mask = pipe.scheduler.training_target(inputs["input_mask_latents"], noise_mask, timestep)
        loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())  # 使用 latents_mask
        loss += loss_mask

    return loss
```

### 2.2 问题详细说明

#### Flow Matching 训练原理

Flow Matching 的训练目标是：给定一个带噪声的 latent `x_t`，模型需要预测去噪目标 `v = x_1 - x_0`（即噪声减去原始信号）。

正确的训练流程应该是：
```
1. 原始 latent: x_0 = input_latents
2. 生成噪声: ε ~ N(0, I)
3. 加噪声: x_t = add_noise(x_0, ε, t)
4. 模型输入: x = x_t
5. 模型输出: v_pred = model(x, t, context)
6. 训练目标: v_target = training_target(x_0, ε, t)
7. Loss: MSE(v_pred, v_target)
```

#### Video Loss 的正确实现 ✅

```python
# 1. 生成噪声
noise_video = torch.randn_like(inputs["input_latents"])

# 2. 加噪声
inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise_video, timestep)

# 3. 模型预测（使用加噪声后的 latents）
video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

# 4. 计算训练目标（使用原始 latent 和 noise）
training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)

# 5. 计算 Loss
loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
```

**对应关系正确**：
- 模型输入：`latents = add_noise(input_latents, noise_video, t)`
- 训练目标：`training_target(input_latents, noise_video, t)`
- Loss：`MSE(model(add_noise(...)), training_target(...))`

#### Mask Loss 的错误实现 ❌

```python
# 1. 生成噪声
noise_mask = torch.randn_like(inputs["input_mask_latents"])

# 2. 加噪声
latents_mask = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)

# 3. 计算训练目标
training_target_mask = pipe.scheduler.training_target(inputs["input_mask_latents"], noise_mask, timestep)

# 4. 计算 Loss ⚠️ 问题在这里！
loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
```

**问题分析**：

1. `latents_mask` 被计算出来，但**没有被传递给模型**
2. `mask_pred` 是在第 20 行 `model_fn(...)` 时计算的
3. `model_fn` 接收的参数包括 `mask=inputs["input_mask_latents"]`（原始未加噪声的）
4. `model_fn_wan_mask_dualflow` 在训练模式下 (`mask_only=True`) 的实现：

```python
# diffsynth/pipelines/wan_video.py:1754-1766
if mask_only:
    video_pred, mask_pred = dit(
        x=mask,  # 这里使用的是原始的 input_mask_latents！
        mask=mask,
        timestep=timestep,
        ...
        mask_only=True,
    )
```

**对应关系错误**：
- 模型输入：`mask = input_mask_latents`（原始，未加噪声）❌
- 训练目标：`training_target(input_mask_latents, noise_mask, t)` ✅
- Loss：`MSE(model(input_mask_latents), training_target(input_mask_latents, noise_mask, t))`

### 2.3 问题总结

| 项目 | Video Loss | Mask Loss |
|------|------------|-----------|
| 模型输入 | `add_noise(input_latents, noise_video, t)` ✅ | `input_mask_latents`（原始）❌ |
| 训练目标 | `training_target(input_latents, noise_video, t)` ✅ | `training_target(input_mask_latents, noise_mask, t)` ✅ |
| 对应关系 | ✅ 正确 | ❌ 不匹配 |

**结果**：模型在训练 mask 分支时，使用的是未加噪声的原始 latent 作为输入，但训练目标是基于加噪声后的 latent 计算的。这导致训练信号完全错误，模型无法正确学习去噪过程。

---

## 3. 修复方案

### 3.1 方案概述

修复的核心是：**将加噪声后的 `latents_mask` 传递给模型作为输入**。

修改涉及两个文件：
1. `diffsynth/diffusion/loss.py` - 在 `FlowMatchSFTLossDualFlow` 中准备 `latents_mask`
2. `diffsynth/pipelines/wan_video.py` - 在 `model_fn_wan_mask_dualflow` 中使用 `latents_mask`

### 3.2 具体修复代码

#### 修复 1: `diffsynth/diffusion/loss.py`

```python
def FlowMatchSFTLossDualFlow(pipe: BasePipeline, **inputs):
    """Loss function for WanMaskModelDualFlow with separate video and mask outputs."""
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    loss = 0.0

    # === Video Loss ===
    noise_video = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise_video, timestep)

    # === Prepare Mask Latents === 🔧 修复：提前准备加噪声的 mask latent
    if inputs.get("input_mask_latents") is not None:
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        inputs["latents_mask"] = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
        # 保存 noise_mask 用于计算训练目标
        inputs["noise_mask"] = noise_mask

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # Handle mask-only mode (video_pred is None)
    if video_pred is not None:
        training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)
        loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
        loss += loss_video

    # === Mask Loss === 🔧 修复：使用保存的 noise_mask 计算训练目标
    if inputs.get("input_mask_latents") is not None:
        training_target_mask = pipe.scheduler.training_target(
            inputs["input_mask_latents"],
            inputs["noise_mask"],  # 使用保存的 noise_mask
            timestep
        )
        loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
        loss += loss_mask

    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss
```

**关键修改点**：
1. 在调用 `model_fn` **之前**计算 `latents_mask` 并存入 `inputs["latents_mask"]`
2. 保存 `noise_mask` 到 `inputs["noise_mask"]`，后续用于计算训练目标
3. 使用保存的 `inputs["noise_mask"]` 计算训练目标

#### 修复 2: `diffsynth/pipelines/wan_video.py`

```python
def model_fn_wan_mask_dualflow(
    dit: WanMaskModelDualFlow,
    latents: torch.Tensor = None,
    latents_mask: torch.Tensor = None,  # 🔧 新增参数：加噪声后的 mask latent
    mask: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    clip_feature: Optional[torch.Tensor] = None,
    y: Optional[torch.Tensor] = None,
    use_gradient_checkpointing: bool = False,
    use_gradient_checkpointing_offload: bool = False,
    mask_only: bool = True,
    **kwargs,
):
    if mask_only:
        # Training mode: only compute mask branch for efficiency
        # 🔧 修复：使用 latents_mask（加噪声后的）作为输入，如果存在的话
        mask_input = latents_mask if latents_mask is not None else mask

        video_pred, mask_pred = dit(
            x=mask_input,  # 使用加噪声后的 mask latent
            mask=mask_input,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            mask_only=True,
        )
    else:
        # Inference mode: compute both video and mask branches
        video_pred, mask_pred = dit(
            x=latents,  # Use video latents for video branch
            mask=mask,  # Use mask latents for mask branch
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            mask_only=False,
        )
    return video_pred, mask_pred
```

**关键修改点**：
1. 新增参数 `latents_mask`：接收加噪声后的 mask latent
2. 在 `mask_only=True` 模式下，优先使用 `latents_mask` 作为输入
3. 如果 `latents_mask` 不存在（推理模式），则回退使用 `mask`

### 3.3 修复后的数据流

```
FlowMatchSFTLossDualFlow:
    1. noise_video ~ N(0, I)
    2. inputs["latents"] = add_noise(input_latents, noise_video, t)
    3. noise_mask ~ N(0, I)
    4. inputs["latents_mask"] = add_noise(input_mask_latents, noise_mask, t)  🔧 新增
    5. inputs["noise_mask"] = noise_mask  🔧 新增
    6. video_pred, mask_pred = model_fn(..., latents=inputs["latents"], mask=inputs["input_mask_latents"], latents_mask=inputs["latents_mask"], ...)
        ↓
    model_fn_wan_mask_dualflow (mask_only=True):
        1. mask_input = latents_mask  🔧 使用加噪声后的
        2. video_pred, mask_pred = dit(x=mask_input, mask=mask_input, ..., mask_only=True)
            ↓
        WanMaskModelDualFlow.forward(mask_only=True):
            1. mask_pred = forward_mask(mask_input, ...)  # 输入是加噪声后的
        ↓
    训练目标计算:
        1. training_target_mask = training_target(input_mask_latents, noise_mask, t)
        2. loss_mask = MSE(mask_pred, training_target_mask)
```

**修复后的对应关系**：
- 模型输入：`mask_input = latents_mask = add_noise(input_mask_latents, noise_mask, t)` ✅
- 训练目标：`training_target(input_mask_latents, noise_mask, t)` ✅
- Loss：`MSE(model(add_noise(...)), training_target(...))` ✅

---

## 4. 验证方案

### 4.1 单元测试建议

```python
import torch
from diffsynth.diffusion.loss import FlowMatchSFTLossDualFlow
from diffsynth.pipelines.wan_video import WanVideoPipeline

def test_mask_loss_correctness():
    """验证 mask loss 的输入与训练目标对应关系"""

    # 创建模拟 pipeline 和输入
    pipe = WanVideoPipeline()
    inputs = {
        "input_latents": torch.randn(1, 4, 17, 60, 104),
        "input_mask_latents": torch.randn(1, 4, 17, 60, 104),
        "context": torch.randn(1, 128, 1536),
    }

    # 修复后，确保：
    # 1. inputs["latents_mask"] 存在且是加噪声后的
    # 2. mask_pred 是基于 inputs["latents_mask"] 的预测
    # 3. training_target_mask 是基于 inputs["input_mask_latents"] 和 inputs["noise_mask"] 的

    # 保存原始 mask latent
    original_mask_latents = inputs["input_mask_latents"].clone()

    # 运行一次前向传播
    loss = FlowMatchSFTLossDualFlow(pipe, **inputs)

    # 验证
    assert "latents_mask" in inputs, "latents_mask 应该被创建"
    assert "noise_mask" in inputs, "noise_mask 应该被保存"
    assert not torch.allclose(inputs["latents_mask"], original_mask_latents), \
        "latents_mask 应该是加噪声后的，应该与原始不同"
```

### 4.2 训练监控指标

修复后，可以监控以下指标来验证训练是否正常：

1. **Mask Loss 与 Video Loss 的比例**：两者应该在相似的量级
2. **Loss 下降趋势**：训练过程中 mask loss 应该逐步下降
3. **生成质量**：训练后生成的 mask 应该与 ground truth 一致

---

## 5. 影响范围分析

### 5.1 受影响的训练任务

- 所有使用 `task="sft:dual"` 的训练任务
- 涉及文件：
  - `diffsynth/diffusion/loss.py`
  - `diffsynth/pipelines/wan_video.py`

### 5.2 不受影响的部分

- `task="sft"`：标准单分支训练不受影响
- `task="direct_distill"`：蒸馏训练不受影响
- 推理模式 (`mask_only=False`)：不受影响

### 5.3 迁移影响

修复后，已有的 checkpoint 需要重新训练，因为之前的训练存在 bug。

---

## 6. 总结

### 6.1 问题本质

`FlowMatchSFTLossDualFlow` 中的 mask loss 计算存在**输入与目标不匹配**的问题：
- 模型使用原始（未加噪声）的 mask latent 作为输入
- 但训练目标是基于加噪声后的 mask latent 计算的

### 6.2 修复核心

1. 在 `FlowMatchSFTLossDualFlow` 中，将加噪声后的 `latents_mask` 存入 `inputs`
2. 在 `model_fn_wan_mask_dualflow` 中，使用 `latents_mask` 作为 mask 分支的输入

### 6.3 修改文件

| 文件 | 修改内容 |
|------|----------|
| `diffsynth/diffusion/loss.py` | 添加 `latents_mask` 和 `noise_mask` 的计算和存储 |
| `diffsynth/pipelines/wan_video.py` | `model_fn_wan_mask_dualflow` 新增 `latents_mask` 参数并使用 |

### 6.4 修复后的优势

- 训练信号正确，模型可以正确学习去噪过程
- Mask 分支的训练过程与 Video 分支保持一致
- 符合 Flow Matching 的标准训练范式
