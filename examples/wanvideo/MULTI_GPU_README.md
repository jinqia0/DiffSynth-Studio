# Multi-GPU Batch Inference for Wan2.1-T2V

使用多 GPU 数据并行加速 Wan2.1-T2V 批量推理的脚本。

## 输入格式

使用简单的文本文件，每行一个 prompt：

```
prompts.txt 示例：

一只活泼的小狗在绿茵茵的草地上迅速奔跑
一名宇航员身穿太空服，面朝镜头骑着一匹机械马在火星表面驰骋
# 这是注释行，会被跳过
一只猫在温暖的阳光下慵懒地睡在窗台上
```

- 每行对应一个 prompt
- 行号从 1 开始（用于命名输出文件）
- 空行和 `#` 开头的注释行会被自动跳过

## 输出文件命名

格式：`video_{gpu_id}_{line_number}.mp4`

| 变量 | 说明 | 示例 |
|------|------|------|
| `gpu_id` | 处理该样本的 GPU ID | 0, 1, 2, 3 |
| `line_number` | prompt 在文件中的行号 | 1, 2, 3, ... |

**示例输出：**
```
output_multi_gpu/
├── video_0_1.mp4   # GPU 0 处理 prompts.txt 第 1 行
├── video_0_2.mp4   # GPU 0 处理 prompts.txt 第 2 行
├── video_1_3.mp4   # GPU 1 处理 prompts.txt 第 3 行
├── video_1_4.mp4   # GPU 1 处理 prompts.txt 第 4 行
└── ...
```

## 快速开始

### 方法 1: 使用 Shell 脚本（推荐）

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/examples/wanvideo

# 使用默认 prompts.txt 和所有可用 GPU
./run_multi_gpu_inference.sh

# 指定使用 4 张 GPU
./run_multi_gpu_inference.sh --num_gpus 4

# 使用自定义 prompts 文件
./run_multi_gpu_inference.sh --prompts_path ./data/my_prompts.txt --output_dir ./output

# 只处理前 10 个 prompts（测试用）
./run_multi_gpu_inference.sh --prompts_path ./data/my_prompts.txt --max_prompts 10

# 自定义视频参数
./run_multi_gpu_inference.sh \
    --prompts_path ./data/my_prompts.txt \
    --num_gpus 4 \
    --height 640 \
    --width 1152 \
    --num_frames 121 \
    --num_inference_steps 30
```

### 方法 2: 直接运行 Python 脚本

```bash
python multi_gpu_inference.py \
    --prompts_path ./data/my_prompts.txt \
    --output_dir ./output \
    --num_gpus 4
```

## 命令行参数

### 基本参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--prompts_path` | `prompts.txt` | prompts 文本文件路径 |
| `--output_dir` | `output_multi_gpu` | 输出目录 |
| `--model_id` | `Wan-AI/Wan2.1-T2V-1.3B` | HuggingFace 模型 ID |
| `--model_path` | `None` | 本地模型目录路径（优先于 --model_id） |
| `--lora_path` | `None` | LoRA checkpoint 文件路径 |
| `--lora_rank` | `32` | LoRA rank（需与训练配置匹配） |
| `--lora_scale` | `1.0` | LoRA 缩放因子（调整 LoRA 强度） |
| `--num_gpus` | `全部可用` | 使用的 GPU 数量 |
| `--max_prompts` | `None (全部)` | 最大处理数量 |

### 视频参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--height` | 480 | 视频高度 |
| `--width` | 832 | 视频宽度 |
| `--num_frames` | 81 | 帧数 |
| `--fps` | 15 | 输出视频帧率 |
| `--quality` | 5 | 视频质量 (1-10) |

### 推理参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--num_inference_steps` | 50 | 推理步数 |
| `--cfg_scale` | 5.0 | 分类器自由引导强度 |
| `--global_seed` | 42 | 全局随机种子 |
| `--negative_prompt` | 默认负向提示 | 负向提示词 |
| `--tiled` | `True` | 启用分块 VAE |
| `--no_tiled` | `False` | 禁用分块 VAE |

### 其他参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--tile_height` | 30 | 分块 VAE 高度 |
| `--tile_width` | 52 | 分块 VAE 宽度 |
| `--verbose` | `False` | 详细输出 |

## prompts.txt 格式

```
# 这是注释，会被忽略

第一行 prompt
第二行 prompt
第三行 prompt

# 空行也会被忽略
第四行 prompt
```

**规则：**
- 每行一个 prompt
- 行号从 1 开始
- `#` 开头的行视为注释
- 空行会被跳过

## 本地模型路径

使用本地已下载的模型可以避免重复下载，节省时间和带宽。

### 目录结构

本地模型目录需要包含以下文件：

```
/path/to/model/
├── diffusion_pytorch_model.safetensors      # DiT 模型权重
├── models_t5_umt5-xxl-enc-bf16.pth          # T5 文本编码器
├── Wan2.1_VAE.pth                           # VAE 编码器/解码器
└── google/
    └── umt5-xxl/                            # Tokenizer 配置
        ├── tokenizer.json
        └── ...
```

### 使用本地模型

```bash
# 方法 1: 使用 shell 脚本
./run_multi_gpu_inference.sh \
    --model_path /home/user/models/Wan2.1-T2V-1.3B \
    --prompts_path ./my_prompts.txt

# 方法 2: 使用 Python 脚本
python multi_gpu_inference.py \
    --model_path /home/user/models/Wan2.1-T2V-1.3B \
    --prompts_path ./my_prompts.txt \
    --num_gpus 4
```

### 优先级说明

- `--model_path` 优先级高于 `--model_id`
- 指定 `--model_path` 时，`--model_id` 会被忽略
- 不指定 `--model_path` 时，从 HuggingFace 下载模型

## LoRA 支持

支持加载 LoRA (Low-Rank Adaptation) checkpoint 来适配特定风格或功能。

### LoRA 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--lora_path` | `None` | LoRA checkpoint 文件路径 |
| `--lora_rank` | `32` | LoRA rank（必须与训练时的配置匹配） |
| `--lora_scale` | `1.0` | LoRA 缩放因子，控制 LoRA 效果强度 |

### LoRA 目标模块

默认的 LoRA 目标模块匹配训练配置 `--lora_target_modules "q,k,v,o,ffn.0,ffn.2"`：

```python
["q", "k", "v", "o", "ffn.0", "ffn.2"]
```

这覆盖了 DiT 中所有的注意力层投影（q/k/v/o）和 FFN 层（ffn.0, ffn.2），确保与训练时使用的目标模块一致。

### LoRA Scale 说明

- `1.0`：使用原始 LoRA 权重
- `0.5`：减弱 LoRA 效果到 50%
- `2.0`：增强 LoRA 效果到 200%
- `0.0`：相当于不加载 LoRA

**使用建议：**
- 训练时用 `lora_alpha = lora_rank`（默认）
- 推理时可通过 `--lora_scale` 调整效果强度
- 如果 LoRA 效果过强，降低 scale（如 0.5-0.8）
- 如果 LoRA 效果不明显，提高 scale（如 1.2-2.0）

## 运行示例

### 示例 1: 使用默认 prompts.txt

```bash
# 默认会使用当前目录下的 prompts.txt
./run_multi_gpu_inference.sh
```

### 示例 2: 自定义 prompts 文件

创建 `my_prompts.txt`：
```
A man and a boy, both in white robes, stand near a large circular hole
A woman in a light blue top sits in a black office chair, holding a baby
Two soccer players run side by side on the field
```

运行：
```bash
./run_multi_gpu_inference.sh \
    --prompts_path ./my_prompts.txt \
    --output_dir ./output
```

### 示例 3: 限制处理数量（测试）

只处理前 N 个 prompts，不需要修改原始文件：

```bash
# 只处理前 10 个 prompts
./run_multi_gpu_inference.sh \
    --prompts_path ./my_prompts.txt \
    --max_prompts 10 \
    --num_gpus 4

# 只处理前 5 个，用于快速测试
python multi_gpu_inference.py \
    --prompts_path ./my_prompts.txt \
    --max_prompts 5
```

### 示例 4: 使用本地模型路径

使用已下载的本地模型，避免重复下载：

```bash
# 本地模型目录结构：
# /path/to/model/
# ├── diffusion_pytorch_model.safetensors
# ├── models_t5_umt5-xxl-enc-bf16.pth
# ├── Wan2.1_VAE.pth
# └── google/
#     └── umt5-xxl/

./run_multi_gpu_inference.sh \
    --model_path /path/to/model \
    --prompts_path ./my_prompts.txt
```

### 示例 5: 使用 LoRA

加载 LoRA checkpoint 适配已训练的特定风格或功能：

```bash
# 使用 LoRA checkpoint
./run_multi_gpu_inference.sh \
    --lora_path /path/to/lora.safetensors \
    --lora_rank 32 \
    --lora_scale 1.0 \
    --prompts_path ./my_prompts.txt \
    --num_gpus 4

# 调整 LoRA 强度（0.5 = 减弱 LoRA 效果，2.0 = 增强 LoRA 效果）
python multi_gpu_inference.py \
    --lora_path /path/to/lora.safetensors \
    --lora_rank 32 \
    --lora_scale 0.5 \
    --prompts_path ./my_prompts.txt
```

### 示例 6: 高分辨率视频生成

```bash
./run_multi_gpu_inference.sh \
    --prompts_path ./my_prompts.txt \
    --height 720 \
    --width 1280 \
    --num_frames 121 \
    --num_inference_steps 50 \
    --cfg_scale 7.0
```

## 性能说明

### 模型加载

模型在每个 worker 进程启动时加载 **一次**，后续所有样本都复用已加载的模型：

```
进程启动: [加载模型 30s] → 模型常驻内存
Sample 1: [推理 5min]
Sample 2: [推理 5min]
Sample 3: [推理 5min]
...
```

### 吞吐量

| GPU 数量 | 100 个 prompts 预估时间 | 吞吐量提升 |
|----------|----------------------|------------|
| 1 | ~8.5 小时 | 1x |
| 2 | ~4.3 小时 | 2x |
| 4 | ~2.1 小时 | 4x |
| 8 | ~1.1 小时 | 8x |

*注：假设每个视频生成 5 分钟（含加载时间）*

### 显存占用

每个 GPU 进程独立加载模型：

| 模型 | 单 GPU 显存占用 |
|------|----------------|
| Wan2.1-T2V-1.3B | ~12 GB (with tiled) |
| Wan2.1-T2V-14B | ~40 GB (with tiled) |

## 故障排查

### 问题 1: prompts.txt 找不到

```
Warning: Prompts file xxx not found. Using default prompts.
```

**解决方案：** 确保 prompts.txt 文件路径正确，或使用绝对路径。

### 问题 2: CUDA Out of Memory

**解决方案：**
- 降低分辨率：`--height 360 --width 640`
- 减少帧数：`--num_frames 49`
- 启用分块 VAE（默认已启用）：`--tiled`

### 问题 3: 部分样本失败

**解决方案：**
- 检查 prompts.txt 格式是否正确
- 使用 `--verbose` 查看详细错误信息
- 失败的样本不影响其他样本，可以重新处理失败的行

## 与其他方案对比

| 方案 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **数据并行 (本方案)** | 吞吐量最大化，简单可靠 | 每个进程独立加载模型 | 大规模批量推理 |
| USP (序列并行) | 单个样本推理更快 | 框架原生支持 | 超高分辨率/长视频 |
| Tensor Parallel | 支持更大模型 | 实现复杂，通信开销 | 14B+ 大模型 |

## 许可证

本脚本遵循 DiffSynth-Studio 的开源许可证。
