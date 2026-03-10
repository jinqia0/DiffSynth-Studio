# 自定义 DiT 模型集成 - 快速参考

## 🚀 5 分钟快速集成

### Step 1: 计算 Hash (30 秒)

```bash
python tools/compute_model_hash.py /path/to/your_model.safetensors
```

**输出示例**:
```
✓ Model hash: a1b2c3d4e5f6789...
```

---

### Step 2: 添加配置 (2 分钟)

编辑 `diffsynth/configs/model_configs.py`，在 `wan_series` 中添加:

```python
{
    "model_hash": "a1b2c3d4e5f6789...",  # Step 1 的输出
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.your_model.YourModelClass",
    "extra_kwargs": {
        "hidden_size": 4096,
        "depth": 32,
        # 你的参数...
    }
}
```

---

### Step 3: 添加识别逻辑 (2 分钟)

编辑 `diffsynth/pipelines/wan_video.py`:

```python
# 1. 导入模型
from ..models.your_model import YourModelClass

# 2. 在 model_fn_wan_video() 中添加
def model_fn_wan_video(dit, ...):
    if isinstance(dit, YourModelClass):
        return model_fn_your_model(dit, latents, timestep, context, ...)
    # ... 其他模型 ...

# 3. 实现 model_fn
def model_fn_your_model(dit, latents, timestep, context, **kwargs):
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

---

### Step 4: 测试 (30 秒)

```bash
python -c "
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.core import ModelConfig
pipe = WanVideoPipeline.from_pretrained(
    model_configs=[ModelConfig(model_id='your-org/YourModel', origin_file_pattern='model.safetensors')],
    device='cuda'
)
print(f'✓ 模型类型: {type(pipe.dit)}')
"
```

---

## 📋 模型接口要求

### 必需的 `__init__` 参数

```python
class YourModelClass(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,        # VAE latent 通道数
        out_channels: int = 16,       # 输出通道数
        hidden_size: int = 4096,      # 隐藏层维度
        depth: int = 32,              # Transformer 层数
        num_heads: int = 32,          # 注意力头数
        patch_size = (1, 2, 2),       # 3D patch 大小
        caption_channels: int = 4096, # 文本特征维度
        **kwargs
    ):
```

### 必需的 `forward` 签名

```python
def forward(
    self,
    hidden_states: torch.Tensor,      # [B, C, T, H, W] 噪声 latents
    timestep: torch.Tensor,            # [B] 时间步
    encoder_hidden_states: torch.Tensor,  # [B, N, caption_channels] 文本特征
    encoder_attention_mask: Optional[torch.Tensor] = None,  # [B, N] mask
    **kwargs
) -> torch.Tensor:  # 返回 [B, C, T, H, W] 预测噪声
```

---

## 🔧 常用配置模板

### 基础配置（最小化）

```python
{
    "model_hash": "YOUR_HASH",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.your_model.YourModelClass",
}
```

### 带自定义参数

```python
{
    "model_hash": "YOUR_HASH",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.your_model.YourModelClass",
    "extra_kwargs": {
        "hidden_size": 4096,
        "depth": 32,
        "num_heads": 32,
        "patch_size": [1, 2, 2],
        "mlp_ratio": 4,
    }
}
```

### 带权重转换器

```python
{
    "model_hash": "YOUR_HASH",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.your_model.YourModelClass",
    "state_dict_converter": "diffsynth.models.your_model.YourModelStateDictConverter",
    "extra_kwargs": {...}
}
```

---

## 🐛 常见错误速查

### Hash 不匹配

```
ValueError: Cannot detect the model type. Model hash: xyz123...
```

**解决**: 重新计算 hash 并更新配置
```bash
python tools/compute_model_hash.py /path/to/model.safetensors
```

---

### 导入失败

```
ModuleNotFoundError: No module named 'diffsynth.models.your_model'
```

**解决**: 检查文件路径和类名
- 文件: `diffsynth/models/your_model.py`
- 类: `YourModelClass`
- 配置: `"diffsynth.models.your_model.YourModelClass"`

---

### Forward 参数错误

```
TypeError: forward() got an unexpected keyword argument '...'
```

**解决**: 在 forward 签名中添加 `**kwargs`
```python
def forward(self, hidden_states, timestep, encoder_hidden_states, **kwargs):
```

---

### 形状不匹配

```
RuntimeError: Expected input shape [...], got [...]
```

**解决**: 检查以下配置
- `in_channels = 16` (Wan VAE)
- `out_channels = 16`
- `patch_size = (1, 2, 2)` (时间维度不压缩)

---

## 📊 训练命令模板

### Full Fine-tuning

```bash
accelerate launch --config_file examples/wanvideo/model_training/full/accelerate_config_14B.yaml \
  examples/wanvideo/model_training/train.py \
  --dataset_base_path data/video_dataset \
  --dataset_metadata_path data/metadata.csv \
  --height 480 --width 832 --num_frames 17 \
  --model_id_with_origin_paths "your-org/YourModel:model.safetensors,Wan-AI/Wan2.1-T2V-14B:models_t5_umt5-xxl-enc-bf16.pth,Wan-AI/Wan2.1-T2V-14B:Wan2.1_VAE.pth" \
  --learning_rate 1e-5 \
  --num_epochs 2 \
  --output_path "./models/your_model_full" \
  --trainable_models "dit"
```

### LoRA Fine-tuning

```bash
accelerate launch examples/wanvideo/model_training/train.py \
  --dataset_base_path data/video_dataset \
  --dataset_metadata_path data/metadata.csv \
  --height 480 --width 832 --num_frames 17 \
  --model_id_with_origin_paths "your-org/YourModel:model.safetensors,..." \
  --learning_rate 1e-4 \
  --num_epochs 5 \
  --output_path "./models/your_model_lora" \
  --lora_base_model "dit" \
  --lora_target_modules "attn.qkv,attn.proj,ffn.w1,ffn.w2" \
  --lora_rank 32
```

---

## 🔍 调试技巧

### 验证模型加载

```python
from diffsynth.pipelines.wan_video import WanVideoPipeline
from diffsynth.core import ModelConfig

pipe = WanVideoPipeline.from_pretrained(
    model_configs=[ModelConfig(model_id="your-org/YourModel", origin_file_pattern="model.safetensors")],
    device="cuda"
)

print(f"模型类型: {type(pipe.dit)}")
print(f"参数量: {sum(p.numel() for p in pipe.dit.parameters()) / 1e9:.2f}B")
```

### 测试 Forward

```python
import torch

dummy_input = {
    "hidden_states": torch.randn(1, 16, 17, 60, 104, device="cuda", dtype=torch.bfloat16),
    "timestep": torch.tensor([500], device="cuda"),
    "encoder_hidden_states": torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16),
}

with torch.no_grad():
    output = pipe.dit(**dummy_input)
    print(f"输入形状: {dummy_input['hidden_states'].shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
```

### 检查参数是否可训练

```python
trainable = sum(p.numel() for p in pipe.dit.parameters() if p.requires_grad)
total = sum(p.numel() for p in pipe.dit.parameters())
print(f"可训练参数: {trainable / 1e9:.2f}B / {total / 1e9:.2f}B ({100 * trainable / total:.2f}%)")
```

---

## 📚 参考资源

- **完整指南**: `CUSTOM_DIT_INTEGRATION_GUIDE.md`
- **Hash 计算工具**: `tools/compute_model_hash.py`
- **LongCat 示例**: `diffsynth/models/longcat_video_dit.py`
- **Wan 示例**: `diffsynth/models/wan_video_dit.py`
- **Pipeline 代码**: `diffsynth/pipelines/wan_video.py`

---

## ⚡ 快速检查清单

在提交代码前，确认以下项目：

- [ ] 已计算正确的 model hash
- [ ] 已添加配置到 `model_configs.py`
- [ ] 模型类实现了必需的接口
- [ ] 已在 `wan_video.py` 中添加识别逻辑
- [ ] 已实现对应的 `model_fn_*` 函数
- [ ] 测试通过：模型能正常加载
- [ ] 测试通过：forward 能正常执行
- [ ] 测试通过：能在小数据集上训练

---

## 💡 提示

1. **优先参考现有模型**: LongCat 和 Wan 是很好的参考实现
2. **保持接口一致**: 尽量与现有模型保持相同的接口
3. **渐进式开发**: 先实现基础功能，再添加高级特性
4. **充分测试**: 在小数据集上验证后再大规模训练

---

**需要帮助？** 查看完整指南 `CUSTOM_DIT_INTEGRATION_GUIDE.md` 获取详细说明和故障排查。
