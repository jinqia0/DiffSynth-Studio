# Wan2.1-T2V-1.3B-MaskDualFlow 训练流程分析

本文档详细分析 `examples/wanvideo/model_training/mask/Wan2.1-T2V-1.3B-MaskDualFlow.sh` 训练脚本启动后的关键步骤。

---

## 1. 训练启动脚本概览

### 启动脚本配置
**文件位置**: `examples/wanvideo/model_training/mask/Wan2.1-T2V-1.3B-MaskDualFlow.sh`

```bash
accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_metadata_path data/dataset_mask/metadata.csv \
  --data_file_keys "video,input_mask" \
  --extra_inputs "input_mask" \
  --height 480 \
  --width 832 \
  --num_frames 65 \
  --model_paths '[...]' \
  --trainable_models "dit" \
  --lora_base_model "dit" \
  --lora_target_modules ".*(first|second)_mask_branch.*\.(q|k|v|o|ffn\.(0|2))" \
  --lora_rank 32 \
  --task "sft:dual" \
  --use_gradient_checkpointing
```

**关键参数说明**:
- `task="sft:dual"`: 使用DualFlow架构的监督微调
- `lora_target_modules`: 只在mask分支的特定层添加LoRA
- `extra_inputs "input_mask"`: 训练时需要额外输入mask数据

---

## 2. 模型构造流程

### 2.1 主入口: `train.py` 中的 `WanTrainingModule.__init__`

**文件位置**: `examples/wanvideo/model_training/train.py:9-73`

```python
class WanTrainingModule(DiffusionTrainingModule):
    def __init__(self, ...):
        # 1. 解析模型配置
        model_configs = self.parse_model_configs(model_paths, ...)

        # 2. 加载WanVideoPipeline
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            audio_processor_config=audio_processor_config
        )

        # 3. 设置训练模式和LoRA
        self.switch_pipe_to_training_mode(
            self.pipe, trainable_models,
            lora_base_model, lora_target_modules, lora_rank, ...
        )
```

### 2.2 Pipeline模型加载

**文件位置**: `diffsynth/pipelines/wan_video.py:103-178`

```python
@staticmethod
def from_pretrained(torch_dtype, device, model_configs, ...):
    # 1. 初始化Pipeline
    pipe = WanVideoPipeline(device=device, torch_dtype=torch_dtype)

    # 2. 下载并加载模型
    model_pool = pipe.download_and_load_models(model_configs, vram_limit)

    # 3. 获取各个模型组件
    dit = model_pool.fetch_model("wan_video_dit", index=2)
    pipe.dit = dit  # 这是 WanMaskModelDualFlow
    pipe.vae = model_pool.fetch_model("wan_video_vae")
    pipe.text_encoder = model_pool.fetch_model("wan_video_text_encoder")
    ...
```

### 2.3 DualFlow模型架构

**文件位置**: `diffsynth/models/wan_video_dit_mask_dualflow.py:32-244`

#### 模型结构概览
```
WanMaskModelDualFlow
├── first_video_branch: DiTBlock x 10
├── first_mask_branch: DiTBlock x 10
├── shared_blocks: DiTBlock x 10  # 跨模态交互
├── second_video_branch: DiTBlock x 10
└── second_mask_branch: DiTBlock x 10
```

#### 初始化代码
```python
def __init__(self, ffn_dim, eps, num_heads,
             first_branch_blocks=10, shared_blocks=10, second_branch_blocks=10, ...):
    # 创建四个分支模块
    self.first_video_branch, self.first_mask_branch = [
        self._make_block_list(first_branch_blocks) for _ in range(2)
    ]
    self.shared_blocks = self._make_block_list(shared_blocks)
    self.second_video_branch, self.second_mask_branch = [
        self._make_block_list(second_branch_blocks) for _ in range(2)
    ]
```

#### 前向传播
```python
def forward(self, x, mask, timestep, context, clip_feature, y,
            use_gradient_checkpointing=False, mask_only=False):
    """
    x: 视频latent (b, c, f, h, w)
    mask: mask latent (b, 1, f, h, w)
    返回: (video_pred, mask_pred)
    """
    if mask_only:
        # 训练模式: 只计算mask分支
        mask_pred = self.forward_mask(mask, timestep, context, clip_feature, y, ...)
        return None, mask_pred

    # 推理模式: 同时计算视频和mask分支
    video_pred = self.forward_video(x, timestep, context, clip_feature, y, ...)
    mask_pred = self.forward_mask(mask, timestep, context, clip_feature, y, ...)
    return video_pred, mask_pred
```

### 2.4 LoRA注入

**文件位置**: `diffsynth/diffusion/training_module.py:191-231`

```python
def switch_pipe_to_training_mode(self, pipe, trainable_models,
                                  lora_base_model, lora_target_modules, lora_rank, ...):
    # 1. 冻结非训练模型
    pipe.freeze_except(["dit"])

    # 2. 添加LoRA到dit模型
    if lora_base_model == "dit":
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            target_modules=lora_target_modules
        )
        model = inject_adapter_in_model(lora_config, pipe.dit)
        setattr(pipe, "dit", model)
```

**LoRA目标模块正则表达式**:
```
.*(first|second)_mask_branch.*\.(q|k|v|o|ffn\.(0|2))
```
- 只在`first_mask_branch`和`second_mask_branch`中的注意力和FFN层添加LoRA
- 包括：self_attn的q/k/v/o、ffn的第0和第2个线性层

---

## 3. 数据加载流程

### 3.1 Dataset初始化

**文件位置**: `examples/wanvideo/model_training/train.py:180-204`

```python
dataset = UnifiedDataset(
    base_path=args.dataset_base_path,
    metadata_path=args.dataset_metadata_path,  # data/dataset_mask/metadata.csv
    data_file_keys=["video", "input_mask"],    # CSV中的列名
    repeat=args.dataset_repeat,
    main_data_operator=UnifiedDataset.default_video_operator(
        height=480, width=832, num_frames=65,
        height_division_factor=16, width_division_factor=16,
        time_division_factor=4, time_division_remainder=1,
    ),
    special_operator_map={
        "input_mask": ToAbsolutePath(base_path) >> LoadMask(
            args.num_frames, 4, 1,
            frame_processor=ImageCropAndResize(args.height, args.width, ...)
        ),
    }
)
```

### 3.2 Mask加载操作符

**文件位置**: `diffsynth/core/data/operators.py` (LoadMask实现)

```python
class LoadMask(DataProcessingOperator):
    """加载mask数据，处理为PIL Image列表"""
    def __call__(self, data: str):
        # 读取mask文件，转换为PIL Image列表
        # 支持多种格式: 视频、图片序列等
        ...
```

### 3.3 Mask预处理Unit: WanVideoUnit_MaskVideoEmbedder

**文件位置**: `diffsynth/pipelines/wan_video.py:497-553`

```python
class WanVideoUnit_MaskVideoEmbedder(PipelineUnit):
    """将mask tensor编码为latent空间"""
    def process(self, pipe, input_mask, tiled, tile_size, tile_stride):
        # 1. 转换为PIL Image (灰度 -> RGB)
        mask_images = []
        for frame in input_mask:
            img = Image.fromarray(frame, mode='L').convert('RGB')
            mask_images.append(img)

        # 2. 使用VAE编码 (与视频相同的编码流程)
        mask_video = pipe.preprocess_video(mask_images)
        mask_latents = pipe.vae.encode(mask_video, device=pipe.device,
                                      tiled=tiled, tile_size=tile_size, ...)
        # 输出: (B, C, f, h, w) 格式的latent

        return {"input_mask_latents": mask_latents}
```

### 3.4 数据输入流程

```
CSV metadata.csv
    ↓
UnifiedDataset
    ├─ video: LoadVideo → Resize → [PIL Image]
    └─ input_mask: LoadMask → Resize → [PIL Image]
    ↓
get_pipeline_inputs() → inputs_shared, inputs_posi, inputs_nega
    ↓
Pipeline Units处理
    ├─ WanVideoUnit_MaskVideoEmbedder → input_mask_latents
    ├─ WanVideoUnit_InputVideoEmbedder → input_latents
    └─ WanVideoUnit_PromptEmbedder → context
    ↓
forward(data, inputs)
```

---

## 4. 模型推理流程

### 4.1 前向传播入口: `WanTrainingModule.forward`

**文件位置**: `examples/wanvideo/model_training/train.py:152-158`

```python
def forward(self, data, inputs=None):
    # 1. 准备输入
    if inputs is None:
        inputs = self.get_pipeline_inputs(data)

    # 2. 转移数据到设备
    inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)

    # 3. 通过Pipeline Units处理
    for unit in self.pipe.units:
        inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)

    # 4. 计算Loss
    loss = self.task_to_loss[self.task](self.pipe, *inputs)
    return loss
```

### 4.2 Pipeline Units执行流程

**文件位置**: `diffsynth/pipelines/wan_video.py:57-82`

```python
self.units = [
    WanVideoUnit_ShapeChecker(),           # 检查形状
    WanVideoUnit_NoiseInitializer(),       # 初始化噪声
    WanVideoUnit_PromptEmbedder(),         # 文本编码
    WanVideoUnit_InputVideoEmbedder(),     # 视频编码
    WanVideoUnit_MaskVideoEmbedder(),      # Mask编码 ★关键
    ...
]
```

### 4.3 DualFlow模型函数

**文件位置**: `diffsynth/pipelines/wan_video.py:1741-1780`

```python
def model_fn_wan_mask_dualflow(dit, latents, mask, timestep, context,
                               clip_feature, y, use_gradient_checkpointing,
                               mask_only=True, **kwargs):
    """DualFlow模型前向传播"""
    if mask_only:
        # 训练模式: 只计算mask分支
        video_pred, mask_pred = dit(
            x=mask,              # mask latent作为输入
            mask=mask,
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            mask_only=True,      # 只返回mask_pred
        )
    else:
        # 推理模式: 同时计算视频和mask
        video_pred, mask_pred = dit(
            x=latents,           # 视频latent
            mask=mask,           # mask latent
            timestep=timestep,
            context=context,
            clip_feature=clip_feature,
            y=y,
            mask_only=False,
        )
    return video_pred, mask_pred
```

### 4.4 完整推理流程图

```
输入数据: data = {video, input_mask, prompt}
    ↓
get_pipeline_inputs(data)
    ├─ inputs_shared = {video, num_frames, height, width, ...}
    ├─ inputs_posi = {prompt}
    └─ inputs_nega = {}
    ↓
Pipeline Units处理:
    WanVideoUnit_InputVideoEmbedder → input_latents (视频VAE编码)
    WanVideoUnit_MaskVideoEmbedder → input_mask_latents (Mask VAE编码) ★
    WanVideoUnit_PromptEmbedder → context (文本编码)
    ↓
pipe.unit_runner() 返回:
    (inputs_shared, inputs_posi, inputs_nega)
    其中 inputs_shared 包含:
        - latents: 初始噪声
        - input_latents: 真实视频latent
        - input_mask_latents: 真实mask latent ★
        - context: 文本embedding
    ↓
FlowMatchSFTLossDualFlow(pipe, **inputs)
    ├─ 随机采样timestep
    ├─ 给input_latents加噪声
    ├─ dit.forward(x=noisy_latents, mask=input_mask_latents, ...)  ★
    └─ 返回loss
```

---

## 5. Loss计算流程

### 5.1 Loss函数选择

**文件位置**: `examples/wanvideo/model_training/train.py:62-70`

```python
self.task_to_loss = {
    "sft": lambda pipe, *args: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
    "sft:dual": lambda pipe, *args: FlowMatchSFTLossDualFlow(pipe, **inputs_shared, **inputs_posi),
}
```

对于 `task="sft:dual"`，使用 `FlowMatchSFTLossDualFlow`

### 5.2 FlowMatchSFTLossDualFlow实现

**文件位置**: `diffsynth/diffusion/loss.py:5-38`

```python
def FlowMatchSFTLossDualFlow(pipe: BasePipeline, **inputs):
    """DualFlow模型的Flow Matching Loss"""

    # 1. 随机采样timestep
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id]

    loss = 0.0

    # === Video Loss === (标准Flow Matching)
    noise_video = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise_video, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    video_pred, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    if video_pred is not None:
        training_target_video = pipe.scheduler.training_target(inputs["input_latents"], noise_video, timestep)
        loss_video = torch.nn.functional.mse_loss(video_pred.float(), training_target_video.float())
        loss += loss_video

    # === Mask Loss === (相同流程) ★
    if inputs.get("input_mask_latents") is not None:
        # 1. 生成mask噪声
        noise_mask = torch.randn_like(inputs["input_mask_latents"])
        # 2. 添加噪声
        latents_mask = pipe.scheduler.add_noise(inputs["input_mask_latents"], noise_mask, timestep)
        # 3. 计算训练目标
        training_target_mask = pipe.scheduler.training_target(inputs["input_mask_latents"], noise_mask, timestep)
        # 4. MSE Loss
        loss_mask = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
        loss += loss_mask

    # 应用权重
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss
```

### 5.3 Flow Matching原理

Flow Matching是一种扩散模型训练方法，其核心思想是：

1. **加噪过程**:
   ```
   x_t = (1 - t) * x_0 + t * ε
   ```
   其中 `t` 是归一化的timestep，`ε` 是随机噪声

2. **训练目标**:
   ```
   v_θ(x_t, t) = x_1 - x_0 = ε - x_0
   ```
   预测从 `x_t` 到 `x_1` 的速度向量

3. **Loss**:
   ```
   L = E_{t,x_0,ε}[||v_θ((1-t)x_0 + tε, t) - (ε - x_0)||²]
   ```

### 5.4 DualFlow Loss计算流程图

```
inputs = {
    input_latents: (B, C, f, h, w)    # 真实视频latent
    input_mask_latents: (B, C, f, h, w)  # 真实mask latent
    context: (B, seq_len, dim)       # 文本embedding
    ...
}
    ↓
随机采样 timestep t ∈ [0, 1000]
    ↓
===== Video分支 =====
noise_video ~ N(0, I)
noisy_video_latents = add_noise(input_latents, noise_video, t)
    ↓
model_fn(noisy_video_latents, input_mask_latents, timestep, context, ...)
    ↓
WanMaskModelDualFlow.forward(
    x=noisy_video_latents,    # 视频分支输入
    mask=input_mask_latents,  # mask分支输入
    mask_only=False           # 推理模式，两者都计算
)
    ↓
video_pred (来自video分支)
    ↓
training_target_video = training_target(input_latents, noise_video, t)
loss_video = MSE(video_pred, training_target_video)
    ↓

===== Mask分支 =====
noise_mask ~ N(0, I)
noisy_mask_latents = add_noise(input_mask_latents, noise_mask, t)
    ↓
mask_pred (来自mask分支)
    ↓
training_target_mask = training_target(input_mask_latents, noise_mask, t)
loss_mask = MSE(mask_pred, training_target_mask)
    ↓

total_loss = (loss_video + loss_mask) * training_weight(t)
```

---

## 6. 训练循环流程

### 6.1 训练任务启动

**文件位置**: `diffsynth/diffusion/runner.py:8-47`

```python
def launch_training_task(accelerator, dataset, model, model_logger, args):
    # 1. 创建优化器 (只训练LoRA参数)
    optimizer = torch.optim.AdamW(
        model.trainable_modules(),  # 只返回requires_grad=True的参数
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # 2. 创建DataLoader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        shuffle=True,
        collate_fn=lambda x: x[0],
        num_workers=num_workers
    )

    # 3. 使用Accelerator准备
    model, optimizer, dataloader, scheduler = accelerator.prepare(...)

    # 4. 训练循环
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                optimizer.zero_grad()

                # 前向传播
                loss = model(data)  # → WanTrainingModule.forward()

                # 反向传播
                accelerator.backward(loss)

                # 优化器更新
                optimizer.step()

                # 日志和保存
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
```

### 6.2 完整训练流程图

```
启动脚本: Wan2.1-T2V-1.3B-MaskDualFlow.sh
    ↓
accelerate launch train.py
    ↓
1. 解析参数 (wan_parser)
    ├─ --task "sft:dual"
    ├─ --trainable_models "dit"
    ├─ --lora_target_modules ".*(first|second)_mask_branch.*"
    └─ --extra_inputs "input_mask"
    ↓
2. 创建Dataset (UnifiedDataset)
    ├─ 读取 metadata.csv
    ├─ 配置 video → LoadVideo
    └─ 配置 input_mask → LoadMask ★
    ↓
3. 创建Model (WanTrainingModule)
    ├─ 加载WanVideoPipeline
    │   ├─ dit: WanMaskModelDualFlow ★
    │   ├─ vae, text_encoder, ...
    │   └─ model_fn = model_fn_wan_mask_dualflow
    ├─ 冻结非dit模型
    └─ 注入LoRA到mask分支 ★
    ↓
4. 训练循环 (launch_training_task)
    └─ for epoch in epochs:
        └─ for batch in dataloader:
            ├─ optimizer.zero_grad()
            ├─ loss = model.forward(batch)
            │   ├─ 准备输入 (get_pipeline_inputs)
            │   ├─ Pipeline Units处理
            │   │   └─ WanVideoUnit_MaskVideoEmbedder → input_mask_latents ★
            │   └─ loss = FlowMatchSFTLossDualFlow(**inputs)
            │       ├─ 随机采样timestep
            │       ├─ video_pred, mask_pred = dit.forward(...)
            │       ├─ loss_video = MSE(video_pred, target_video)
            │       └─ loss_mask = MSE(mask_pred, target_mask) ★
            ├─ accelerator.backward(loss)
            ├─ optimizer.step()
            └─ 保存checkpoint (on_step_end)
                └─ 只保存LoRA参数 (export_trainable_state_dict)
```

---

## 7. 关键代码位置总结

| 步骤 | 文件位置 | 关键函数/类 |
|------|----------|-------------|
| 启动脚本 | `examples/wanvideo/model_training/mask/Wan2.1-T2V-1.3B-MaskDualFlow.sh` | - |
| 参数解析 | `examples/wanvideo/model_training/train.py:161-170` | `wan_parser()` |
| Dataset创建 | `examples/wanvideo/model_training/train.py:180-204` | `UnifiedDataset` |
| Mask加载 | `diffsynth/core/data/operators.py` | `LoadMask` |
| Model初始化 | `examples/wanvideo/model_training/train.py:9-73` | `WanTrainingModule.__init__()` |
| Pipeline加载 | `diffsynth/pipelines/wan_video.py:103-178` | `WanVideoPipeline.from_pretrained()` |
| DualFlow模型 | `diffsynth/models/wan_video_dit_mask_dualflow.py:32-244` | `WanMaskModelDualFlow` |
| LoRA注入 | `diffsynth/diffusion/training_module.py:191-231` | `switch_pipe_to_training_mode()` |
| Pipeline Units | `diffsynth/pipelines/wan_video.py:57-82` | `self.units` |
| Mask Embedding | `diffsynth/pipelines/wan_video.py:497-553` | `WanVideoUnit_MaskVideoEmbedder` |
| 前向传播 | `examples/wanvideo/model_training/train.py:152-158` | `WanTrainingModule.forward()` |
| DualFlow模型函数 | `diffsynth/pipelines/wan_video.py:1741-1780` | `model_fn_wan_mask_dualflow()` |
| Loss计算 | `diffsynth/diffusion/loss.py:5-38` | `FlowMatchSFTLossDualFlow()` |
| 训练循环 | `diffsynth/diffusion/runner.py:8-47` | `launch_training_task()` |

---

## 8. DualFlow架构特点总结

### 8.1 模型结构特点
1. **双分支架构**: 独立的video分支和mask分支
2. **共享中间层**: `shared_blocks`实现跨模态交互
3. **LoRA训练**: 只训练mask分支的部分层

### 8.2 数据流特点
1. **双输入**: 同时需要视频和mask数据
2. **独立编码**: 视频和mask分别通过VAE编码
3. **相同格式**: 两者都以相同的latent格式处理

### 8.3 Loss特点
1. **双重Loss**: 同时优化视频和mask生成
2. **Flow Matching**: 使用连续时间扩散方法
3. **相同权重**: video和maskloss同等重要

### 8.4 训练特点
1. **部分训练**: 只训练mask分支的LoRA参数
2. **梯度检查点**: 启用以节省显存
3. **分布式训练**: 使用accelerate进行多GPU训练
