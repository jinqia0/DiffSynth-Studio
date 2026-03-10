# Batch Comparison: Mask Modulation vs Baseline

这个脚本从 `data/dataset_mask/metadata.csv` 中选取指定数量的数据，为每条数据生成两个版本的视频：
1. **Baseline 版本**：使用标准 Wan2.1-T2V-1.3B 模型（无 mask 调制）
2. **Mask Modulation 版本**：使用训练好的 WanMaskModulationModel（带 mask 调制）

---

## 文件说明

| 文件 | 说明 |
|------|------|
| `batch_compare_mask_vs_baseline.py` | 主 Python 脚本 |
| `batch_compare_mask_vs_baseline.sh` | Shell 包装脚本 |
| `BATCH_COMPARISON_README.md` | 本文档 |

---

## 使用方法

### 方法 1：使用 Shell 脚本（推荐）

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio

# 添加执行权限
chmod +x examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh

# 运行（生成所有 20 条数据的两个版本）
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh

# 只生成 5 条数据
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh --num_samples 5

# 只生成 baseline 版本
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh --baseline_only

# 只生成 mask 调制版本
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh --mask_only

# 自定义输出目录
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh --output_dir my_output

# 自定义生成参数
./examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.sh \
    --height 720 \
    --width 1280 \
    --num_frames 81 \
    --num_inference_steps 30 \
    --cfg_scale 3.0
```

### 方法 2：直接使用 Python 脚本

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio

# 生成所有 20 条数据的两个版本
python examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.py

# 自定义参数
python examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.py \
    --csv_path data/dataset_mask/metadata.csv \
    --num_samples 10 \
    --output_dir output_test \
    --height 480 \
    --width 832 \
    --num_frames 65 \
    --num_inference_steps 50 \
    --cfg_scale 5.0 \
    --seed 42 \
    --baseline_only

# 只生成 mask 调制版本
python examples/wanvideo/model_inference/batch_compare_mask_vs_baseline.py --mask_only
```

---

## 命令行参数

### Python 脚本参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--csv_path` | str | `data/dataset_mask/metadata.csv` | CSV 文件路径 |
| `--num_samples` | int | `20` | 要处理的样本数量 |
| `--full_mask_model_path` | str | 见脚本 | MaskModulation checkpoint 路径 |
| `--base_model_path` | str | `models/Wan-AI/Wan2.1-T2V-1.3B` | Base model 本地路径 |
| `--output_dir` | str | `output_comparison` | 输出目录 |
| `--height` | int | `480` | 视频高度 |
| `--width` | int | `832` | 视频宽度 |
| `--num_frames` | int | `65` | 帧数 |
| `--num_inference_steps` | int | `50` | 推理步数 |
| `--cfg_scale` | float | `5.0` | 分类器自由引导强度 |
| `--seed` | int | `0` | 随机种子 |
| `--device` | str | `cuda` | 使用的设备 |
| `--baseline_only` | flag | `False` | 只生成 baseline 版本 |
| `--mask_only` | flag | `False` | 只生成 mask 调制版本 |

---

## 输出格式

生成的视频命名格式：
```
{video_name}_baseline_seed{seed}.mp4    # Baseline 版本
{video_name}_mask_seed{seed}.mp4        # Mask 调制版本
```

例如：
```
QnU8nTdKTck-00:06:33.320-00:06:35.400_baseline_seed0.mp4
QnU8nTdKTck-00:06:33.320-00:06:35.400_mask_seed0.mp4
```

---

## 示例输出结构

```
output_comparison/
├── QnU8nTdKTck-00:06:33.320-00:06:35.400_baseline_seed0.mp4
├── QnU8nTdKTck-00:06:33.320-00:06:35.400_mask_seed0.mp4
├── Q9Vjvz1NPN8-00:01:05.933-00:01:07.968_baseline_seed1.mp4
├── Q9Vjvz1NPN8-00:01:05.933-00:01:07.968_mask_seed1.mp4
└── ...
```

---

## 性能预估

使用单张 GPU (如 A100 80GB) 处理 20 条数据的预估时间：

| 参数 | 步数 | 单条耗时 | 20条总耗时 |
|------|------|----------|-----------|
| 标准 (50 步) | 50 | ~2-3 分钟 | ~40-60 分钟 |
| 快速 (30 步) | 30 | ~1-2 分钟 | ~20-40 分钟 |

*实际耗时取决于 GPU 性能和配置*

---

## 注意事项

1. **显存需求**：
   - 建议使用至少 24GB 显存的 GPU
   - 如果显存不足，可以降低 `--num_frames` 或 `--num_inference_steps`

2. **模型下载**：
   - Base model 需要存在于 `models/Wan-AI/Wan2.1-T2V-1.3B/` 本地路径
   - MaskModulation checkpoint 需要提前准备

3. **CSV 格式要求**：
   ```
   video,input_mask,prompt
   /path/to/video.mp4,/path/to/mask.npz,"prompt text"
   ```

4. **内存管理**：
   - 脚本会在生成每个视频后调用 `torch.cuda.empty_cache()` 释放显存
   - 如遇 OOM 错误，可以分批处理（使用 `--num_samples` 参数）

---

## 故障排除

### 错误：CUDA out of memory
**解决方案**：
```bash
# 减少帧数或步数
./batch_compare_mask_vs_baseline.sh --num_frames 49 --num_inference_steps 30

# 或分批处理
./batch_compare_mask_vs_baseline.sh --num_samples 5
```

### 错误：No frame_xxxxx keys found in mask file
**原因**：NPZ 文件格式不符合预期（需要 `frame_00000`, `frame_00001` 等键）

### 错误：CSV row X out of range
**原因**：`--num_samples` 超过了 CSV 文件的总行数

---

## 扩展功能

### 生成对比表格

生成完成后，可以创建一个 CSV 记录所有生成结果：

```python
import csv
import os

output_dir = "output_comparison"
results = []

for file in sorted(os.listdir(output_dir)):
    if file.endswith(".mp4"):
        parts = file.replace(".mp4", "").split("_seed")
        video_name = parts[0]
        seed = parts[1]
        version = "baseline" if "_baseline_" in file else "mask"
        results.append({
            "video": video_name,
            "version": version,
            "seed": seed,
            "file": file
        })

with open(f"{output_dir}/generation_summary.csv", "w") as f:
    writer = csv.DictWriter(f, fieldnames=["video", "version", "seed", "file"])
    writer.writeheader()
    writer.writerows(results)

print(f"Summary saved to {output_dir}/generation_summary.csv")
```

---

## 相关文档

- [Wan2.1-T2V-1.3B-MaskModulation.py](./Wan2.1-T2V-1.3B-MaskModulation.py) - 单条数据 mask 调制推理
- [Wan2.1-T2V-1.3B.py](./Wan2.1-T2V-1.3B.py) - 标准 Wan2.1-T2V-1.3B 推理
