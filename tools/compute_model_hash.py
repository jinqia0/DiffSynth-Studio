#!/usr/bin/env python3
"""
计算模型文件的 hash 值，用于注册到 DiffSynth-Studio 的 ModelPool

用法:
    python tools/compute_model_hash.py /path/to/model.safetensors
    python tools/compute_model_hash.py /path/to/model-*.safetensors
    python tools/compute_model_hash.py /path/to/model.safetensors --verbose
"""

import sys
import os
import argparse
import glob
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from diffsynth.core.loader import hash_model_file, load_keys_dict


def format_size(num_params):
    """格式化参数量"""
    if num_params >= 1e9:
        return f"{num_params / 1e9:.2f}B"
    elif num_params >= 1e6:
        return f"{num_params / 1e6:.2f}M"
    elif num_params >= 1e3:
        return f"{num_params / 1e3:.2f}K"
    else:
        return str(num_params)


def analyze_model_structure(model_path, verbose=False):
    """分析模型结构"""
    print(f"\n{'=' * 70}")
    print(f"分析模型: {model_path}")
    print(f"{'=' * 70}\n")

    # 加载参数字典
    try:
        keys_dict = load_keys_dict(model_path)
    except Exception as e:
        print(f"✗ 错误: 无法加载模型文件")
        print(f"  {e}")
        return None

    # 统计参数
    total_params = 0
    param_groups = {}

    for key, shape in keys_dict.items():
        # 计算参数量
        if isinstance(shape, (list, tuple)):
            num_params = 1
            for dim in shape:
                num_params *= dim
            total_params += num_params

            # 按模块分组
            module = key.split('.')[0] if '.' in key else 'root'
            if module not in param_groups:
                param_groups[module] = {'count': 0, 'params': 0}
            param_groups[module]['count'] += 1
            param_groups[module]['params'] += num_params

    # 打印基本信息
    print(f"📊 模型统计:")
    print(f"  - 总参数量: {format_size(total_params)} ({total_params:,})")
    print(f"  - 参数张量数: {len(keys_dict)}")
    print(f"  - 模块数量: {len(param_groups)}")

    # 打印模块分布
    print(f"\n📦 模块分布:")
    sorted_groups = sorted(param_groups.items(), key=lambda x: x[1]['params'], reverse=True)
    for module, stats in sorted_groups[:10]:  # 只显示前 10 个
        print(f"  - {module:30s}: {stats['count']:4d} 张量, {format_size(stats['params']):>8s} 参数")
    if len(sorted_groups) > 10:
        print(f"  ... 还有 {len(sorted_groups) - 10} 个模块")

    # Verbose 模式：显示所有参数
    if verbose:
        print(f"\n🔍 详细参数列表:")
        sorted_keys = sorted(keys_dict.items())
        for key, shape in sorted_keys[:50]:  # 限制显示前 50 个
            shape_str = "x".join(map(str, shape)) if isinstance(shape, (list, tuple)) else str(shape)
            print(f"  - {key:60s}: {shape_str}")
        if len(sorted_keys) > 50:
            print(f"  ... 还有 {len(sorted_keys) - 50} 个参数")

    return keys_dict


def generate_config_template(model_hash, model_path, keys_dict):
    """生成配置模板"""
    # 尝试推断模型类型
    sample_keys = list(keys_dict.keys())[:20]
    keys_str = ",".join(sample_keys)

    model_type = "unknown"
    model_class = "diffsynth.models.your_model.YourModelClass"

    # 简单的启发式判断
    if "blocks" in keys_str and "attn.qkv" in keys_str:
        if "cross_attn" in keys_str:
            model_type = "longcat-like (single-stream)"
        else:
            model_type = "wan-like (dual-stream)"
    elif "transformer_blocks" in keys_str:
        model_type = "flux-like"
    elif "double_blocks" in keys_str:
        model_type = "flux2-like"

    print(f"\n{'=' * 70}")
    print(f"📝 配置模板")
    print(f"{'=' * 70}\n")

    print(f"将以下配置添加到 diffsynth/configs/model_configs.py 的对应 series 列表中:\n")

    print(f"{{")
    print(f'    # Example: ModelConfig(model_id="your-org/YourModel", origin_file_pattern="{Path(model_path).name}")')
    print(f'    "model_hash": "{model_hash}",')
    print(f'    "model_name": "wan_video_dit",  # 或自定义名称')
    print(f'    "model_class": "{model_class}",')
    print(f'    # 可选: 如果模型需要非默认参数')
    print(f'    "extra_kwargs": {{')
    print(f'        "hidden_size": 4096,')
    print(f'        "depth": 32,')
    print(f'        "num_heads": 32,')
    print(f'        # 添加你的参数...')
    print(f'    }},')
    print(f'    # 可选: 如果需要权重转换')
    print(f'    # "state_dict_converter": "diffsynth.models.your_model.YourModelStateDictConverter",')
    print(f"}},")

    print(f"\n💡 检测到的模型类型: {model_type}")
    print(f"\n⚠️  请根据实际情况修改 model_class 和 extra_kwargs!")


def main():
    parser = argparse.ArgumentParser(
        description="计算模型文件的 hash 值并生成配置模板",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 计算单个文件的 hash
  python tools/compute_model_hash.py /path/to/model.safetensors

  # 计算分片模型的 hash (自动合并)
  python tools/compute_model_hash.py /path/to/model-*.safetensors

  # 显示详细信息
  python tools/compute_model_hash.py /path/to/model.safetensors --verbose

  # 不包含参数形状（通常不推荐）
  python tools/compute_model_hash.py /path/to/model.safetensors --no-shape
        """
    )
    parser.add_argument(
        "model_path",
        type=str,
        help="模型文件路径（支持 .safetensors 和 .pth/.bin，支持通配符）"
    )
    parser.add_argument(
        "--no-shape",
        action="store_true",
        help="不包含参数形状（通常不推荐，会导致不同形状的模型产生相同 hash）"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="显示详细的参数列表"
    )
    parser.add_argument(
        "--no-template",
        action="store_true",
        help="不生成配置模板"
    )

    args = parser.parse_args()

    # 处理通配符
    if "*" in args.model_path:
        matched_files = sorted(glob.glob(args.model_path))
        if not matched_files:
            print(f"✗ 错误: 没有找到匹配的文件: {args.model_path}")
            sys.exit(1)
        model_path = matched_files
        print(f"🔍 找到 {len(matched_files)} 个文件:")
        for f in matched_files:
            print(f"  - {f}")
    else:
        model_path = args.model_path
        if not os.path.exists(model_path):
            print(f"✗ 错误: 文件不存在: {model_path}")
            sys.exit(1)

    # 分析模型结构
    keys_dict = analyze_model_structure(model_path, verbose=args.verbose)
    if keys_dict is None:
        sys.exit(1)

    # 计算 hash
    print(f"\n{'=' * 70}")
    print(f"🔐 计算模型 Hash")
    print(f"{'=' * 70}\n")

    try:
        with_shape = not args.no_shape
        model_hash = hash_model_file(model_path, with_shape=with_shape)
        print(f"✓ Model hash: {model_hash}")
        print(f"  (with_shape={with_shape})")
    except Exception as e:
        print(f"✗ 错误: 无法计算 hash")
        print(f"  {e}")
        sys.exit(1)

    # 生成配置模板
    if not args.no_template:
        generate_config_template(model_hash, model_path if isinstance(model_path, str) else model_path[0], keys_dict)

    print(f"\n{'=' * 70}")
    print(f"✅ 完成!")
    print(f"{'=' * 70}\n")


if __name__ == "__main__":
    main()
