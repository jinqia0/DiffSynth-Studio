# 如何让 ModelPool 支持自定义 DiT 模型

本指南详细说明如何将自定义的 DiT 模型集成到 DiffSynth-Studio 的 ModelPool 系统中。

## 目录
1. [快速开始](#1-快速开始)
2. [详细步骤](#2-详细步骤)
3. [高级配置](#3-高级配置)
4. [完整示例](#4-完整示例)
5. [故障排查](#5-故障排查)

---

## 1. 快速开始

### 最简流程（3 步）

```bash
# Step 1: 计算模型 hash
python -c "
from diffsynth.core.loader import hash_model_file
model_hash = hash_model_file('/path/to/your_model.safetensors')
print(f'Model hash: {model_hash}')
"

# Step 2: 添加配置到 diffsynth/configs/model_configs.py
# 在 wan_series 列表中添加你的模型配置

# Step 3: 使用模型训练
accelerate launch examples/wanvideo/model_training/train.py \
  --model_id_with_origin_paths "your-org/YourModel:model.safetensors,..."
```

---

## 2. 详细步骤

### Step 1: 准备自定义 DiT 模型

#### 1.1 创建模型类

在 `diffsynth/models/` 下创建你的模型文件，例如 `custom_dit.py`:

```python
# diffsynth/models/custom_dit.py

import torch
import torch.nn as nn
from typing import Tuple, Optional

class CustomDiT(nn.Module):
    """
    自定义 DiT 模型

    Args:
        in_channels: 输入通道数（通常是 VAE latent 的通道数，如 16）
        out_channels: 输出通道数（通常与 in_channels 相同）
        hidden_size: 隐藏层维度
        depth: Transformer 层数
        num_heads: 注意力头数
        patch_size: 3D patch 大小 (T, H, W)
        caption_channels: 文本特征维度
    """
    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 16,
        hidden_size: int = 4096,
        depth: int = 32,
        num_heads: int = 32,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        caption_channels: int = 4096,
        mlp_ratio: int = 4,
        # 添加你需要的其他参数
    ):
        super().__init__()

        # 保存配置（用于后续访问）
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.caption_channels = caption_channels

        # 定义模型结构
        self.patch_embed = nn.Conv3d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size
        )

        self.time_embed = nn.Sequential(
            nn.Linear(256, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        self.text_embed = nn.Sequential(
            nn.Linear(caption_channels, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_ratio)
            for _ in range(depth)
        ])

        self.final_layer = nn.Linear(hidden_size, out_channels * patch_size[0] * patch_size[1] * patch_size[2])

    def forward(
        self,
        hidden_states: torch.Tensor,  # [B, C, T, H, W]
        timestep: torch.Tensor,       # [B] or [B, T]
        encoder_hidden_states: torch.Tensor,  # [B, N, caption_channels]
        encoder_attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass

        Returns:
            predicted_noise: [B, C, T, H, W]
        """
        # 实现你的 forward 逻辑
        # ...

        return predicted_noise

    @staticmethod
    def state_dict_converter():
        """可选：如果需要从其他格式转换权重"""
        return CustomDiTStateDictConverter()


class TransformerBlock(nn.Module):
    """自定义 Transformer Block"""
    def __init__(self, hidden_size, num_heads, mlp_ratio):
        super().__init__()
        # 实现你的 Transformer block
        pass

    def forward(self, x, context):
        # 实现 forward
        pass


class CustomDiTStateDictConverter:
    """可选：权重转换器"""
    def __init__(self):
        pass

    def from_diffusers(self, state_dict):
        """从 Diffusers 格式转换"""
        return state_dict

    def from_civitai(self, state_dict):
        """从 CivitAI 格式转换"""
        return state_dict
```

#### 1.2 关键接口要求

你的模型**必须**满足以下接口：

```python
def forward(
    self,
    hidden_states: torch.Tensor,      # 噪声 latents
    timestep: torch.Tensor,            # 时间步
    encoder_hidden_states: torch.Tensor,  # 文本特征
    encoder_attention_mask: Optional[torch.Tensor] = None,
    **kwargs  # 其他可选参数
) -> torch.Tensor:
    """返回预测的噪声"""
    pass
```

**重要提示**:
- 输入/输出形状必须与 VAE 兼容
- `hidden_states` 通常是 `[B, C, T, H, W]`，其中 `C=16` (Wan VAE)
- 输出必须是相同形状的噪声预测

---

### Step 2: 计算模型 Hash

#### 2.1 使用脚本计算

创建 `tools/compute_model_hash.py`:

```python
#!/usr/bin/env python3
"""
计算模型文件的 hash 值
"""

import sys
import argparse
from diffsynth.core.loader import hash_model_file

def main():
    parser = argparse.ArgumentParser(description="计算模型文件的 hash")
    parser.add_argument("model_path", type=str, help="模型文件路径（支持 .safetensors 和 .pth）")
    parser.add_argument("--no-shape", action="store_true", help="不包含参数形状（通常不推荐）")
    args = parser.parse_args()

    print(f"正在计算模型 hash: {args.model_path}")
    print("-" * 70)

    try:
        model_hash = hash_model_file(args.model_path, with_shape=not args.no_shape)
        print(f"✓ Model hash: {model_hash}")
        print("-" * 70)
        print("\n将此 hash 添加到 diffsynth/configs/model_configs.py 中")
    except Exception as e:
        print(f"✗ 错误: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
```

使用方法:

```bash
# 单个文件
python tools/compute_model_hash.py /path/to/your_model.safetensors

# 多个分片文件（会自动合并）
python tools/compute_model_hash.py /path/to/model-*.safetensors
```

#### 2.2 在 Python 中计算

```python
from diffsynth.core.loader import hash_model_file

# 单个文件
model_hash = hash_model_file("/path/to/your_model.safetensors")
print(f"Model hash: {model_hash}")

# 多个分片文件
model_files = [
    "/path/to/model-00001-of-00003.safetensors",
    "/path/to/model-00002-of-00003.safetensors",
    "/path/to/model-00003-of-00003.safetensors",
]
model_hash = hash_model_file(model_files)
print(f"Model hash: {model_hash}")
```

#### 2.3 理解 Hash 计算原理

Hash 基于**参数名称和形状**，而非参数值：

```python
# 示例：模型有以下参数
{
    "patch_embed.weight": [4096, 16, 1, 2, 2],
    "patch_embed.bias": [4096],
    "blocks.0.attn.qkv.weight": [12288, 4096],
    ...
}

# 转换为字符串（排序后）
"blocks.0.attn.qkv.weight,blocks.0.attn.qkv.weight:12288_4096,patch_embed.bias,patch_embed.bias:4096,patch_embed.weight,patch_embed.weight:4096_16_1_2_2,..."

# 计算 MD5
hashlib.md5(keys_str.encode("UTF-8")).hexdigest()
# 结果: "abc123def456..."
```

---

### Step 3: 添加模型配置

#### 3.1 编辑 `diffsynth/configs/model_configs.py`

在 `wan_series` 列表中添加你的配置：

```python
# diffsynth/configs/model_configs.py

wan_series = [
    # ... 现有的 Wan 和 LongCat 配置 ...

    # ===== 你的自定义 DiT 模型 =====
    {
        # Example: ModelConfig(model_id="your-org/CustomDiT", origin_file_pattern="model.safetensors")
        "model_hash": "YOUR_COMPUTED_HASH_HERE",  # Step 2 计算的 hash
        "model_name": "wan_video_dit",  # 使用统一名称，或自定义（见下文说明）
        "model_class": "diffsynth.models.custom_dit.CustomDiT",  # 你的模型类路径
        # 可选：如果模型需要非默认参数
        "extra_kwargs": {
            "hidden_size": 4096,
            "depth": 32,
            "num_heads": 32,
            "patch_size": [1, 2, 2],
            # 添加你的自定义参数
        },
        # 可选：如果需要权重转换
        "state_dict_converter": "diffsynth.models.custom_dit.CustomDiTStateDictConverter",
    },
]

# 确保你的配置被包含在 MODEL_CONFIGS 中
MODEL_CONFIGS = qwen_image_series + wan_series + flux_series + flux2_series + z_image_series
```

#### 3.2 配置字段详解

| 字段 | 必需 | 说明 | 示例 |
|------|------|------|------|
| `model_hash` | ✓ | 模型的唯一标识符 | `"abc123def456..."` |
| `model_name` | ✓ | 模型在 Pipeline 中的名称 | `"wan_video_dit"` 或 `"custom_dit"` |
| `model_class` | ✓ | 模型类的完整路径 | `"diffsynth.models.custom_dit.CustomDiT"` |
| `extra_kwargs` | ✗ | 模型构造函数的额外参数 | `{"hidden_size": 4096}` |
| `state_dict_converter` | ✗ | 权重转换器类路径 | `"diffsynth.models.custom_dit.CustomDiTStateDictConverter"` |

#### 3.3 选择 `model_name`

**选项 1: 使用 `"wan_video_dit"`（推荐）**

```python
"model_name": "wan_video_dit",
```

**优点**:
- 无需修改 Pipeline 代码
- 自动集成到现有训练流程
- 可以直接替换 Wan/LongCat 模型

**缺点**:
- 需要在 `model_fn_wan_video()` 中添加 `isinstance()` 检查

**选项 2: 使用自定义名称**

```python
"model_name": "custom_dit",
```

**优点**:
- 独立的模型标识
- 不会与现有模型冲突

**缺点**:
- 需要修改 Pipeline 的 `from_pretrained()` 方法
- 需要实现自定义的 `model_fn_custom_dit()`

---

### Step 4: 集成到 Pipeline（根据 model_name 选择）

#### 4.1 如果使用 `model_name="wan_video_dit"`

在 `diffsynth/pipelines/wan_video.py` 中添加识别逻辑：

```python
# diffsynth/pipelines/wan_video.py

# 1. 导入你的模型类
from ..models.custom_dit import CustomDiT

# 2. 在 model_fn_wan_video() 中添加识别
def model_fn_wan_video(
    dit: WanModel,
    # ... 其他参数 ...
):
    # ... 前置处理 ...

    # ===== 添加你的模型识别 =====
    if isinstance(dit, CustomDiT):
        return model_fn_custom_dit(
            dit=dit,
            latents=latents,
            timestep=timestep,
            context=context,
            # 传递你的模型需要的参数
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
        )

    # LongCat-Video
    if isinstance(dit, LongCatVideoTransformer3DModel):
        return model_fn_longcat_video(...)

    # 标准 Wan Video
    # ...
```

#### 4.2 实现自定义 model_fn

```python
# diffsynth/pipelines/wan_video.py

def model_fn_custom_dit(
    dit: CustomDiT,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    use_gradient_checkpointing=False,
    use_gradient_checkpointing_offload=False,
    **kwargs
):
    """
    自定义 DiT 的 forward wrapper

    Args:
        dit: CustomDiT 模型实例
        latents: [B, C, T, H, W] 噪声 latents
        timestep: [B] 时间步
        context: [B, 1, N, caption_channels] 文本特征

    Returns:
        output: [B, C, T, H, W] 预测的噪声（已取负）
    """
    # 1. 准备输入
    context = context.squeeze(1)  # [B, N, C]
    encoder_attention_mask = torch.any(context != 0, dim=-1).to(torch.int64)

    # 2. 调用模型
    if use_gradient_checkpointing:
        from ..core import gradient_checkpoint_forward
        output = gradient_checkpoint_forward(
            dit,
            use_gradient_checkpointing=True,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=context,
            encoder_attention_mask=encoder_attention_mask,
        )
    else:
        output = dit(
            hidden_states=latents,
            timestep=timestep,
            encoder_hidden_states=context,
            encoder_attention_mask=encoder_attention_mask,
        )

    # 3. Flow Matching 约定：输出取负
    output = -output
    output = output.to(latents.dtype)

    return output
```

#### 4.3 如果使用自定义 `model_name`

需要修改 Pipeline 的 `from_pretrained()` 方法：

```python
# diffsynth/pipelines/wan_video.py

class WanVideoPipeline(BasePipeline):
    def __init__(self, device=get_device_type(), torch_dtype=torch.bfloat16):
        super().__init__(...)
        # ... 现有初始化 ...
        self.custom_dit: CustomDiT = None  # 添加你的模型属性

    @staticmethod
    def from_pretrained(...):
        # ... 现有代码 ...

        # 添加你的模型获取
        pipe.custom_dit = model_pool.fetch_model("custom_dit")

        return pipe
```

然后在 `model_fn_wan_video()` 中处理：

```python
def model_fn_wan_video(dit, custom_dit=None, ...):
    if custom_dit is not None:
        return model_fn_custom_dit(custom_dit, ...)
    # ... 其他逻辑 ...
```

---

### Step 5: 测试集成

#### 5.1 验证模型加载

创建测试脚本 `test_custom_dit_loading.py`:

```python
import torch
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.core import ModelConfig

# 配置模型路径
model_configs = [
    ModelConfig(
        model_id="your-org/CustomDiT",
        origin_file_pattern="model.safetensors"
    ),
    ModelConfig(
        model_id="Wan-AI/Wan2.1-T2V-14B",
        origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"
    ),
    ModelConfig(
        model_id="Wan-AI/Wan2.1-T2V-14B",
        origin_file_pattern="Wan2.1_VAE.pth"
    ),
]

# 加载 Pipeline
pipe = WanVideoPipeline.from_pretrained(
    torch_dtype=torch.bfloat16,
    device="cuda",
    model_configs=model_configs,
)

# 验证模型类型
print(f"DiT 模型类型: {type(pipe.dit)}")
print(f"DiT 模型配置:")
print(f"  - hidden_size: {pipe.dit.hidden_size}")
print(f"  - depth: {pipe.dit.depth}")
print(f"  - num_heads: {pipe.dit.num_heads}")

# 测试 forward
dummy_latents = torch.randn(1, 16, 17, 60, 104, device="cuda", dtype=torch.bfloat16)
dummy_timestep = torch.tensor([500], device="cuda")
dummy_context = torch.randn(1, 1, 256, 4096, device="cuda", dtype=torch.bfloat16)

with torch.no_grad():
    output = pipe.dit(
        hidden_states=dummy_latents,
        timestep=dummy_timestep,
        encoder_hidden_states=dummy_context,
    )
    print(f"✓ Forward pass 成功，输出形状: {output.shape}")
```

运行测试:

```bash
python test_custom_dit_loading.py
```

预期输出:

```
Loading models from: ...
Loaded model: {
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.custom_dit.CustomDiT",
    "extra_kwargs": {...}
}
DiT 模型类型: <class 'diffsynth.models.custom_dit.CustomDiT'>
DiT 模型配置:
  - hidden_size: 4096
  - depth: 32
  - num_heads: 32
✓ Forward pass 成功，输出形状: torch.Size([1, 16, 17, 60, 104])
```

---

## 3. 高级配置

### 3.1 添加 State Dict Converter

如果你的模型权重来自其他框架（如 Diffusers），需要转换键名：

```python
# diffsynth/models/custom_dit.py

class CustomDiTStateDictConverter:
    def __init__(self):
        self.key_mapping = {
            # 从 Diffusers 到 DiffSynth 的键名映射
            "model.patch_embed.proj.weight": "patch_embed.weight",
            "model.patch_embed.proj.bias": "patch_embed.bias",
            # 添加更多映射...
        }

    def from_diffusers(self, state_dict):
        """从 Diffusers 格式转换"""
        new_state_dict = {}
        for old_key, value in state_dict.items():
            # 查找映射
            new_key = self.key_mapping.get(old_key, old_key)

            # 处理通配符映射（例如 blocks.*.attn）
            for pattern, replacement in self.key_mapping.items():
                if "*" in pattern:
                    import re
                    regex = pattern.replace(".", r"\.").replace("*", r"(\d+)")
                    match = re.match(regex, old_key)
                    if match:
                        new_key = replacement.replace("*", match.group(1))
                        break

            new_state_dict[new_key] = value

        return new_state_dict

    def from_civitai(self, state_dict):
        """从 CivitAI 格式转换"""
        # 通常 CivitAI 模型需要去除前缀
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("model.diffusion_model."):
                new_key = key.replace("model.diffusion_model.", "")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        return new_state_dict
```

然后在配置中指定：

```python
{
    "model_hash": "...",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.custom_dit.CustomDiT",
    "state_dict_converter": "diffsynth.models.custom_dit.CustomDiTStateDictConverter",
}
```

### 3.2 支持多种模型变体

如果你有多个模型变体（不同大小），为每个变体添加配置：

```python
wan_series = [
    # CustomDiT-Small (2B)
    {
        "model_hash": "hash_of_small_model",
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.custom_dit.CustomDiT",
        "extra_kwargs": {
            "hidden_size": 2048,
            "depth": 24,
            "num_heads": 16,
        }
    },
    # CustomDiT-Base (4B)
    {
        "model_hash": "hash_of_base_model",
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.custom_dit.CustomDiT",
        "extra_kwargs": {
            "hidden_size": 4096,
            "depth": 32,
            "num_heads": 32,
        }
    },
    # CustomDiT-Large (14B)
    {
        "model_hash": "hash_of_large_model",
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.custom_dit.CustomDiT",
        "extra_kwargs": {
            "hidden_size": 5120,
            "depth": 40,
            "num_heads": 40,
        }
    },
]
```

### 3.3 添加 VRAM 管理支持

如果你的模型很大，可以启用 VRAM 管理：

```python
# diffsynth/configs/vram_management_module_maps.py

VRAM_MANAGEMENT_MODULE_MAPS = {
    # ... 现有映射 ...

    # 为你的模型添加映射
    "diffsynth.models.custom_dit.CustomDiT": {
        "torch.nn.Linear": "diffsynth.core.vram.AutoWrappedLinear",
        "torch.nn.Conv3d": "diffsynth.core.vram.AutoWrappedConv3d",
        # 添加其他需要管理的模块类型
    },
}
```

### 3.4 支持特殊输入（如条件帧、音频等）

如果你的模型需要额外输入：

```python
# 1. 在 model_fn_custom_dit() 中添加参数
def model_fn_custom_dit(
    dit: CustomDiT,
    latents: torch.Tensor = None,
    timestep: torch.Tensor = None,
    context: torch.Tensor = None,
    # ===== 添加你的特殊输入 =====
    audio_embeds: Optional[torch.Tensor] = None,
    reference_image: Optional[torch.Tensor] = None,
    control_signals: Optional[torch.Tensor] = None,
    **kwargs
):
    # 处理特殊输入
    if audio_embeds is not None:
        # 将音频特征融合到模型输入
        pass

    output = dit(
        hidden_states=latents,
        timestep=timestep,
        encoder_hidden_states=context,
        audio_embeds=audio_embeds,
        reference_image=reference_image,
        control_signals=control_signals,
    )

    return -output

# 2. 在 WanTrainingModule 中添加数据处理
# examples/wanvideo/model_training/train.py

def get_pipeline_inputs(self, data):
    inputs_shared = {
        "input_video": data["video"],
        # ===== 添加你的特殊输入 =====
        "audio_embeds": data.get("audio", None),
        "reference_image": data.get("ref_image", None),
        # ...
    }
    return inputs_shared, inputs_posi, inputs_nega
```

---

## 4. 完整示例

### 示例：集成一个简化的 DiT 模型

#### 4.1 模型定义

```python
# diffsynth/models/simple_dit.py

import torch
import torch.nn as nn
from einops import rearrange

class SimpleDiT(nn.Module):
    """
    简化的 DiT 模型示例
    """
    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 16,
        hidden_size: int = 1024,
        depth: int = 12,
        num_heads: int = 16,
        patch_size = (1, 2, 2),
        caption_channels: int = 4096,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size

        # Patch embedding
        self.patch_embed = nn.Conv3d(
            in_channels, hidden_size,
            kernel_size=patch_size, stride=patch_size
        )

        # Time embedding
        self.time_embed = nn.Sequential(
            nn.Linear(256, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # Text embedding
        self.text_proj = nn.Linear(caption_channels, hidden_size)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=num_heads,
                dim_feedforward=hidden_size * 4,
                batch_first=True,
            )
            for _ in range(depth)
        ])

        # Output projection
        self.norm = nn.LayerNorm(hidden_size)
        self.out_proj = nn.Linear(
            hidden_size,
            out_channels * patch_size[0] * patch_size[1] * patch_size[2]
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask = None,
        **kwargs
    ):
        B, C, T, H, W = hidden_states.shape

        # Patch embedding
        x = self.patch_embed(hidden_states)  # [B, hidden_size, T', H', W']
        x = rearrange(x, "B C T H W -> B (T H W) C")

        # Time embedding
        t_emb = self.time_embed(self.sinusoidal_embedding(timestep))
        t_emb = t_emb.unsqueeze(1)  # [B, 1, hidden_size]

        # Text embedding
        text_emb = self.text_proj(encoder_hidden_states)  # [B, N, hidden_size]

        # Concatenate: [time, text, patches]
        x = torch.cat([t_emb, text_emb, x], dim=1)

        # Transformer blocks
        for block in self.blocks:
            x = block(x)

        # Extract patch tokens (skip time and text tokens)
        x = x[:, 1 + text_emb.shape[1]:, :]

        # Output projection
        x = self.norm(x)
        x = self.out_proj(x)

        # Reshape to [B, C, T, H, W]
        T_p, H_p, W_p = self.patch_size
        T_out = T // T_p
        H_out = H // H_p
        W_out = W // W_p
        x = rearrange(
            x,
            "B (T H W) (Tp Hp Wp C) -> B C (T Tp) (H Hp) (W Wp)",
            T=T_out, H=H_out, W=W_out,
            Tp=T_p, Hp=H_p, Wp=W_p, C=self.out_channels
        )

        return x

    @staticmethod
    def sinusoidal_embedding(timesteps, dim=256):
        """Sinusoidal timestep embedding"""
        half_dim = dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=timesteps.device) * -emb)
        emb = timesteps[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb
```

#### 4.2 计算 Hash

```bash
python -c "
from diffsynth.core.loader import hash_model_file
print(hash_model_file('/path/to/simple_dit.safetensors'))
"
# 输出: a1b2c3d4e5f6...
```

#### 4.3 添加配置

```python
# diffsynth/configs/model_configs.py

wan_series = [
    # ... 现有配置 ...
    {
        "model_hash": "a1b2c3d4e5f6...",  # 你的实际 hash
        "model_name": "wan_video_dit",
        "model_class": "diffsynth.models.simple_dit.SimpleDiT",
        "extra_kwargs": {
            "hidden_size": 1024,
            "depth": 12,
            "num_heads": 16,
        }
    },
]
```

#### 4.4 添加 model_fn

```python
# diffsynth/pipelines/wan_video.py

from ..models.simple_dit import SimpleDiT

def model_fn_wan_video(dit, ...):
    # 添加识别
    if isinstance(dit, SimpleDiT):
        return model_fn_simple_dit(dit, latents, timestep, context, ...)

    # ... 其他模型 ...

def model_fn_simple_dit(
    dit: SimpleDiT,
    latents: torch.Tensor,
    timestep: torch.Tensor,
    context: torch.Tensor,
    **kwargs
):
    context = context.squeeze(1)
    encoder_attention_mask = torch.any(context != 0, dim=-1).to(torch.int64)

    output = dit(
        hidden_states=latents,
        timestep=timestep,
        encoder_hidden_states=context,
        encoder_attention_mask=encoder_attention_mask,
    )

    return -output.to(latents.dtype)
```

#### 4.5 训练

```bash
accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path data/video_dataset \
  --dataset_metadata_path data/metadata.csv \
  --height 480 --width 832 --num_frames 17 \
  --model_id_with_origin_paths "your-org/SimpleDiT:model.safetensors,Wan-AI/Wan2.1-T2V-14B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 10 \
  --output_path "./models/simple_dit_trained" \
  --trainable_models "dit"
```

---

## 5. 故障排查

### 5.1 Hash 不匹配错误

**错误信息**:
```
ValueError: Cannot detect the model type. File: /path/to/model.safetensors. Model hash: xyz123...
```

**解决方案**:
1. 重新计算 hash: `python -c "from diffsynth.core.loader import hash_model_file; print(hash_model_file('/path/to/model.safetensors'))"`
2. 确认 hash 已正确添加到 `model_configs.py`
3. 重启 Python 进程以重新加载配置

### 5.2 模型类导入失败

**错误信息**:
```
ModuleNotFoundError: No module named 'diffsynth.models.custom_dit'
```

**解决方案**:
1. 确认文件路径正确: `diffsynth/models/custom_dit.py`
2. 检查 `model_class` 字符串是否正确
3. 确保 `__init__.py` 中导出了模型类（可选）

### 5.3 Forward 参数不匹配

**错误信息**:
```
TypeError: forward() got an unexpected keyword argument 'encoder_hidden_states'
```

**解决方案**:
1. 检查你的 `forward()` 签名是否包含所有必需参数
2. 添加 `**kwargs` 捕获额外参数
3. 在 `model_fn_custom_dit()` 中只传递你的模型需要的参数

### 5.4 形状不匹配错误

**错误信息**:
```
RuntimeError: Expected input shape [B, 16, T, H, W], got [B, 16, 17, 60, 104]
```

**解决方案**:
1. 检查 `patch_size` 配置是否正确
2. 确认 `in_channels` 和 `out_channels` 与 VAE 兼容（通常是 16）
3. 验证输出形状与输入形状一致

### 5.5 训练时 OOM

**错误信息**:
```
torch.cuda.OutOfMemoryError: CUDA out of memory
```

**解决方案**:
1. 启用 gradient checkpointing: `--use_gradient_checkpointing`
2. 减小 batch size 或使用 gradient accumulation
3. 启用 VRAM 管理（见 3.3 节）
4. 使用 FP8 或 INT8 量化（高级）

### 5.6 调试技巧

#### 启用详细日志

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

#### 打印模型结构

```python
print(pipe.dit)
print(f"参数量: {sum(p.numel() for p in pipe.dit.parameters()) / 1e9:.2f}B")
```

#### 测试单步 forward

```python
with torch.no_grad():
    dummy_input = {
        "hidden_states": torch.randn(1, 16, 17, 60, 104, device="cuda", dtype=torch.bfloat16),
        "timestep": torch.tensor([500], device="cuda"),
        "encoder_hidden_states": torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16),
    }
    output = pipe.dit(**dummy_input)
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
```

---

## 6. 最佳实践

### 6.1 开发流程

1. **先在小数据集上测试**: 使用 10-100 个样本验证模型能正常训练
2. **逐步增加复杂度**: 先测试基础功能，再添加高级特性
3. **版本控制**: 为每个模型变体使用不同的 hash 和配置
4. **文档化**: 在配置中添加注释说明模型用途

### 6.2 性能优化

1. **使用 Flash Attention**: 如果可能，替换标准 attention
2. **启用编译**: PyTorch 2.0+ 可以使用 `torch.compile()`
3. **混合精度**: 使用 BF16 或 FP16 训练
4. **数据预处理**: 将 VAE 编码离线完成

### 6.3 兼容性建议

1. **保持接口一致**: 尽量与 Wan/LongCat 的接口保持一致
2. **向后兼容**: 添加新参数时提供默认值
3. **错误处理**: 在 model_fn 中添加输入验证
4. **单元测试**: 为关键功能编写测试

---

## 7. 参考资源

- **LongCat 模型**: `diffsynth/models/longcat_video_dit.py`
- **Wan 模型**: `diffsynth/models/wan_video_dit.py`
- **Pipeline 实现**: `diffsynth/pipelines/wan_video.py`
- **训练脚本**: `examples/wanvideo/model_training/train.py`
- **模型配置**: `diffsynth/configs/model_configs.py`

---

## 8. 总结

集成自定义 DiT 模型到 ModelPool 的核心步骤：

1. ✓ 实现符合接口的模型类
2. ✓ 计算模型文件的 hash
3. ✓ 添加配置到 `model_configs.py`
4. ✓ 在 Pipeline 中添加识别逻辑
5. ✓ 实现自定义 model_fn
6. ✓ 测试和调试

**关键优势**:
- 🚀 自动模型识别，无需手动指定类型
- 🔧 统一的训练接口，支持多种模型
- 📦 模块化设计，易于扩展
- 🎯 与现有框架无缝集成

如有问题，请参考故障排查章节或查看现有模型的实现作为参考。
