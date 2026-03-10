# FlowMatchSFTLossDualFlow Mask Loss Bug 分析与修复（更新版）

## 1. 调用链分析

### 1.1 完整调用流程图

```
FlowMatchSFTLossDualFlow(pipe, **inputs)
    ↓
inputs = {
    "latents": add_noise(input_latents, noise_video, t),  # 加噪声后的 video latent
    "input_latents": input_latents,                       # 原始 video latent
    "input_mask_latents": input_mask_latents,             # 原始 mask latent ❌
}
    ↓
pipe.model_fn(**models, **inputs, timestep=timestep)
    ↓
model_fn_wan_video(...)
    ↓
if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
    model_fn_wan_mask_dualflow(
        dit=dit,
        latents=inputs["latents"],           # 加噪声后的 video latent ✅
        mask=inputs["input_mask_latents"],   # 原始 mask latent ❌
        ...
        mask_only=False,  # 硬编码为 False
    )
        ↓
        mask_only = inputs.get("mask_only", False)  # 从 kwargs 读取
        ↓
        dit.forward(
            x=mask,  # 原始 mask latent ❌
            mask=mask,
            ...
            mask_only=mask_only,
        )
            ↓
            WanMaskModelDualFlow.forward(x=mask, ..., mask_only=False)
                ↓
                video_pred = forward_video(x, ...)  # x 是原始 mask latent ❌
                mask_pred = forward_mask(mask, ...)  # mask 也是原始 ❌
```

### 1.2 关键代码位置

#### 位置 1: `diffsynth/diffusion/loss.py:5-38` - Loss 计算
```python
def FlowMatchSFTLossDualFlow(pipe: BasePipeline, **inputs):
    # Video Loss ✅
    noise_video = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise_video, timestep)

    # Mask Loss ❌ - 问题开始
    if inputs.get("input_mask_latents") is not None:
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        latents_mask = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
        # ⚠️ latents_mask 被计算但未被传递给 model_fn

    # model_fn 被调用，但没有 latents_mask
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # ⚠️ mask_pred 使用的是原始 input_mask_latents，不是加噪声后的 latents_mask
    if inputs.get("input_mask_latents") is not None:
        training_target_mask = pipe.scheduler.training_target(inputs["input_mask_latents"], noise_mask, timestep)
        loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
```

#### 位置 2: `diffsynth/pipelines/wan_video.py:1373-1386` - model_fn_wan_video 调用
```python
def model_fn_wan_video(...):
    ...
    if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
        return model_fn_wan_mask_dualflow(
            dit=dit,
            latents=latents,
            mask=input_mask_latents,  # ⚠️ 这里使用的是原始的 input_mask_latents
            ...
            mask_only=False,  # ⚠️ 硬编码为 False
        )
```

#### 位置 3: `diffsynth/pipelines/wan_video.py:1741-1780` - model_fn_wan_mask_dualflow
```python
def model_fn_wan_mask_dualflow(
    dit: WanMaskModelDualFlow,
    latents: torch.Tensor = None,
    mask: torch.Tensor = None,
    ...,
    mask_only: bool = True,  # ⚠️ 默认值是 True
    **kwargs,
):
    # ⚠️ 实际使用的是 kwargs 中的 mask_only 值（False）
    mask_only = mask_only or kwargs.get("mask_only", False)
    ...
    if mask_only:  # 由于 kwargs 中是 False，这个分支不执行
        ...
    else:
        video_pred, mask_pred = dit(
            x=latents,  # 加噪声后的 video latent
            mask=mask,  # ⚠️ 原始的 input_mask_latents
            ...
            mask_only=False,
        )
```

#### 位置 4: `diffsynth/models/wan_video_dit_mask_dualflow.py:200-244` - WanMaskModelDualFlow.forward
```python
def forward(self, x, mask, timestep, ..., mask_only=False):
    if mask_only:
        # 只计算 mask 分支
        mask_pred = self.forward_mask(mask, ...)
        return None, mask_pred
    else:
        # 同时计算两个分支
        video_pred = self.forward_video(x, ...)
        mask_pred = self.forward_mask(mask, ...)  # ⚠️ mask 是原始的
        return video_pred, mask_pred
```

### 1.3 问题定位总结

| 步骤 | 变量 | 值 | 状态 |
|------|------|-----|------|
| 1. 原始 mask latent | `inputs["input_mask_latents"]` | 原始 | ✅ |
| 2. 生成噪声 | `noise_mask` | ~N(0, I) | ✅ |
| 3. 加噪声 | `latents_mask` | `add_noise(...)` | ❌ 未传递 |
| 4. 传递给 model_fn | `mask=input_mask_latents` | 原始 | ❌ 应该是 `latents_mask` |
| 5. 模型输入 | `dit.forward(mask=...)` | 原始 | ❌ 应该是加噪声后 |
| 6. 训练目标 | `training_target(..., noise_mask)` | 基于噪声 | ✅ |

---

## 2. 问题分析

### 2.1 为什么需要修改 `model_fn_wan_mask_dualflow`

**原因**：

1. **训练和推理需求不同**
   - **训练时**：需要使用加噪声后的 latent (`latents_mask`) 进行去噪预测
   - **推理时**：需要使用纯噪声进行生成

2. **当前设计问题**
   - `model_fn_wan_mask_dualflow` 的 `mask` 参数在训练时接收的是原始 `input_mask_latents`
   - 但训练需要的是加噪声后的 `latents_mask`
   - 推理时，mask 分支确实使用纯噪声（这与 `latents` 类似）

3. **架构一致性**
   - Video 分支：`latents` = `add_noise(input_latents, noise, t)` ✅
   - Mask 分支：`mask` = `input_mask_latents` ❌

### 2.2 两个方案的对比

#### 方案 A: 只修改 `FlowMatchSFTLossDualFlow`，通过 inputs 传递

```python
# loss.py
if inputs.get("input_mask_latents") is not None:
    noise_mask = torch.randn_like(inputs["input_mask_latents"])
    inputs["latents_mask"] = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
    inputs["noise_mask"] = noise_mask

# model_fn_wan_mask_dualflow 保持不变
def model_fn_wan_mask_dualflow(..., mask: torch.Tensor = None, **kwargs):
    mask_only = mask_only or kwargs.get("mask_only", False)
    if mask_only:
        # 问题：mask 输入的是什么？
        # 训练时：需要加噪声后的，但 kwargs["mask"] 是 input_mask_latents
```

**问题**：由于 `model_fn_wan_video` 硬编码 `mask_only=False`，训练时走的是 `else` 分支，此时 `mask=inputs["input_mask_latents"]`（原始），而不是加噪声后的。

#### 方案 B: 同时修改 `loss.py` 和 `wan_video.py`（推荐）

修改 `model_fn_wan_mask_dualflow` 新增 `latents_mask` 参数：

```python
def model_fn_wan_mask_dualflow(
    dit: WanMaskModelDualFlow,
    latents: torch.Tensor = None,
    latents_mask: torch.Tensor = None,  # 🔧 新增：训练时使用
    mask: torch.Tensor = None,          # 推理时使用
    ...,
    **kwargs,
):
    if mask_only:
        # 训练模式：使用 latents_mask（加噪声后的）
        mask_input = latents_mask if latents_mask is not None else mask
        video_pred, mask_pred = dit(
            x=mask_input,
            mask=mask_input,
            ...,
            mask_only=True,
        )
    else:
        # 推理模式
        video_pred, mask_pred = dit(
            x=latents,
            mask=mask,
            ...,
            mask_only=False,
        )
```

**同时需要修改 `model_fn_wan_video` 传递 `latents_mask`**：

```python
if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
    return model_fn_wan_mask_dualflow(
        dit=dit,
        latents=latents,
        latents_mask=kwargs.get("latents_mask"),  # 🔧 从 kwargs 获取
        mask=input_mask_latents,
        ...
        mask_only=False,
    )
```

**优势**：
1. 清晰区分训练和推理的输入
2. 保持接口一致性
3. 不影响现有代码（`latents_mask` 是可选参数）

---

## 3. 最终修复方案

### 3.1 修改 1: `diffsynth/diffusion/loss.py`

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

    # === Prepare Mask Latents === 🔧 修复
    if inputs.get("input_mask_latents") is not None:
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        inputs["latents_mask"] = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
        inputs["noise_mask"] = noise_mask  # 保存用于计算训练目标

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # Handle mask-only mode (video_pred is None)
    if video_pred is not None:
        training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)
        loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
        loss += loss_video

    # === Mask Loss === 🔧 修复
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

### 3.2 修改 2: `diffsynth/pipelines/wan_video.py`

#### 修改 2.1: `model_fn_wan_video` 中传递 `latents_mask`

```python
# 第 1373-1386 行
if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
    return model_fn_wan_mask_dualflow(
        dit=dit,
        latents=latents,
        latents_mask=kwargs.get("latents_mask"),  # 🔧 新增
        mask=input_mask_latents,
        timestep=timestep,
        context=context,
        clip_feature=clip_feature,
        y=y,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        input_mask_latents=input_mask_latents,
        mask_only=False,
    )
```

#### 修改 2.2: `model_fn_wan_mask_dualflow` 新增参数并使用

```python
def model_fn_wan_mask_dualflow(
    dit: WanMaskModelDualFlow,
    latents: torch.Tensor = None,
    latents_mask: torch.Tensor = None,  # 🔧 新增：训练时使用加噪声后的 mask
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
        # 🔧 修复：优先使用 latents_mask（加噪声后的），如果不存在则使用 mask
        mask_input = latents_mask if latents_mask is not None else mask

        video_pred, mask_pred = dit(
            x=mask_input,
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
            mask=mask,  # Use mask latents for mask branch (纯噪声用于生成)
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

### 3.3 修复后的数据流

```
训练时 (FlowMatchSFTLossDualFlow):
    1. noise_video ~ N(0, I)
    2. inputs["latents"] = add_noise(input_latents, noise_video, t)
    3. noise_mask ~ N(0, I)
    4. inputs["latents_mask"] = add_noise(input_mask_latents, noise_mask, t)  🔧
    5. inputs["noise_mask"] = noise_mask  🔧
    6. pipe.model_fn(**inputs, ...)
        ↓
    model_fn_wan_video(..., input_mask_latents=inputs["input_mask_latents"], ...)
        ↓
    model_fn_wan_mask_dualflow(
        dit=dit,
        latents=inputs["latents"],
        latents_mask=inputs["latents_mask"],  # 🔧 从 kwargs 传递
        mask=inputs["input_mask_latents"],
        ...
        mask_only=False,
    )
        ↓
        # 注意：虽然 mask_only=False，但我们需要使用 latents_mask
        # 当前实现会在 mask_only=False 时使用 mask 而不是 latents_mask
        # 这需要进一步的处理
```

### 3.4 进一步修复：设置 `mask_only` 训练模式

由于 `model_fn_wan_video` 硬编码 `mask_only=False`，我们需要在 `loss.py` 中通过 `kwargs` 设置正确的模式：

```python
# 在 FlowMatchSFTLossDualFlow 中
if inputs.get("input_mask_latents") is not None:
    noise_mask = torch.randn_like(inputs["input_mask_latents"])
    inputs["latents_mask"] = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
    inputs["noise_mask"] = noise_mask
    inputs["mask_only"] = True  # 🔧 设置为 True，只训练 mask 分支
```

然后修改 `model_fn_wan_video`：

```python
if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
    # 🔧 从 kwargs 读取 mask_only
    mask_only = kwargs.get("mask_only", False)
    return model_fn_wan_mask_dualflow(
        dit=dit,
        latents=latents,
        latents_mask=kwargs.get("latents_mask"),
        mask=input_mask_latents,
        ...
        mask_only=mask_only,  # 🔧 使用实际的 mask_only 值
    )
```

**最终修复后的完整代码见下一节**。

---

## 4. 最终修复代码（完整版）

### 4.1 文件 1: `diffsynth/diffusion/loss.py`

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

    # === Prepare Mask Latents === 🔧 修复
    if inputs.get("input_mask_latents") is not None:
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        inputs["latents_mask"] = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
        inputs["noise_mask"] = noise_mask
        inputs["mask_only"] = True  # 🔧 设置为 True，只训练 mask 分支

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # Handle mask-only mode (video_pred is None)
    if video_pred is not None:
        training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)
        loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
        loss += loss_video

    # === Mask Loss === 🔧 修复
    if inputs.get("input_mask_latents") is not None:
        training_target_mask = pipe.scheduler.training_target(
            inputs["input_mask_latents"],
            inputs["noise_mask"],
            timestep
        )
        loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
        loss += loss_mask

    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss
```

### 4.2 文件 2: `diffsynth/pipelines/wan_video.py`

#### 修改 2.1: `model_fn_wan_video` (第 1373-1386 行)

```python
if isinstance(dit, WanMaskModelDualFlow) and input_mask_latents is not None:
    # 🔧 修复：从 kwargs 读取 mask_only 和 latents_mask
    mask_only = kwargs.get("mask_only", False)
    return model_fn_wan_mask_dualflow(
        dit=dit,
        latents=latents,
        latents_mask=kwargs.get("latents_mask"),  # 🔧 新增参数
        mask=input_mask_latents,
        timestep=timestep,
        context=context,
        clip_feature=clip_feature,
        y=y,
        use_gradient_checkpointing=use_gradient_checkpointing,
        use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        input_mask_latents=input_mask_latents,
        mask_only=mask_only,  # 🔧 使用实际的 mask_only 值
    )
```

#### 修改 2.2: `model_fn_wan_mask_dualflow` (第 1741-1780 行)

```python
def model_fn_wan_mask_dualflow(
    dit: WanMaskModelDualFlow,
    latents: torch.Tensor = None,
    latents_mask: torch.Tensor = None,  # 🔧 新增：训练时使用加噪声后的 mask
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
        # 🔧 修复：使用 latents_mask（加噪声后的），如果不存在则回退到 mask
        mask_input = latents_mask if latents_mask is not None else mask

        video_pred, mask_pred = dit(
            x=mask_input,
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
            mask=mask,  # Use mask latents for mask branch (纯噪声)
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

---

## 5. 修复验证

### 5.1 预期行为

训练时：
- `mask_only = True`（在 `loss.py` 中设置）
- 模型输入：`latents_mask = add_noise(input_mask_latents, noise_mask, t)` ✅
- 训练目标：`training_target(input_mask_latents, noise_mask, t)` ✅
- 只计算 mask 分支，节省计算资源

推理时：
- `mask_only = False`（默认）
- 模型输入：`mask = 纯噪声` ✅
- 同时计算 video 和 mask 分支

### 5.2 对应关系验证

| 模式 | mask_only | 模型输入 (x) | 模型输入 (mask) | 训练目标 |
|------|-----------|--------------|----------------|----------|
| 训练 (修复前) | False | latents | input_mask_latents ❌ | training_target(...) |
| 训练 (修复后) | True | None | latents_mask ✅ | training_target(...) |
| 推理 | False | latents | 纯噪声 | N/A |

---

## 6. 总结

### 6.1 问题根本原因

1. **`FlowMatchSFTLossDualFlow`** 计算了 `latents_mask` 但没有传递给模型
2. **`model_fn_wan_video`** 硬编码 `mask_only=False`，导致使用原始 `input_mask_latents`
3. **训练信号错误**：模型输入与训练目标不匹配

### 6.2 修复要点

需要修改两个文件：

| 文件 | 修改内容 |
|------|----------|
| `loss.py` | 计算 `latents_mask` 和 `noise_mask`，设置 `mask_only=True` |
| `wan_video.py` | `model_fn_wan_video` 传递 `latents_mask` 和正确 `mask_only`；`model_fn_wan_mask_dualflow` 新增参数并使用 |

### 6.3 修改后的优势

1. **训练正确性**：模型使用加噪声后的 latent 进行去噪预测
2. **架构一致性**：Mask 分支与 Video 分支使用相同的训练范式
3. **计算效率**：训练时只计算 mask 分支（`mask_only=True`）
4. **向后兼容**：不影响推理模式
