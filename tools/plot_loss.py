#!/usr/bin/env python3
"""
绘制 loss_history.json 损失曲线
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict

import matplotlib.pyplot as plt


def load_loss_history(json_path: str) -> List[Dict]:
    """加载损失历史 JSON 文件"""
    with open(json_path, 'r') as f:
        return json.load(f)


def plot_loss(history: List[Dict], output_path: str = None,
              plot_avg: bool = True, moving_avg_window: int = None,
              title: str = None, step_range: tuple = None):
    """
    绘制损失曲线并保存

    Args:
        history: 损失历史数据
        output_path: 输出图片路径 (None 则使用默认路径)
        plot_avg: 是否绘制 avg_loss
        moving_avg_window: 移动平均窗口大小 (None 则不绘制)
        title: 图表标题
        step_range: 步数范围 (min_step, max_step)，None 则使用全部
    """
    steps = [item['step'] for item in history]
    losses = [item['loss'] for item in history]
    avg_losses = [item['avg_loss'] for item in history]

    # 过滤步数范围
    if step_range:
        min_step, max_step = step_range
        filtered = [(s, l, a) for s, l, a in zip(steps, losses, avg_losses)
                    if min_step <= s <= max_step]
        if filtered:
            steps, losses, avg_losses = zip(*filtered)
            steps = list(steps)
            losses = list(losses)
            avg_losses = list(avg_losses)

    fig, ax = plt.subplots(figsize=(12, 6))

    # 绘制原始 loss
    ax.plot(steps, losses, label='Loss', alpha=0.6, linewidth=1)

    # 绘制 avg_loss
    if plot_avg:
        ax.plot(steps, avg_losses, label='Avg Loss', alpha=0.8, linewidth=1.5)

    # 绘制移动平均
    if moving_avg_window and moving_avg_window > 1:
        import numpy as np
        ma_losses = np.convolve(losses, np.ones(moving_avg_window)/moving_avg_window, mode='valid')
        ma_steps = steps[moving_avg_window-1:]
        ax.plot(ma_steps, ma_losses,
                label=f'Moving Avg (w={moving_avg_window})',
                linewidth=2, color='red')

    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    if title:
        ax.set_title(title)
    elif step_range:
        ax.set_title(f'Training Loss History (Step {step_range[0]}-{step_range[1]})')
    else:
        ax.set_title('Training Loss History')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        raise ValueError("output_path 不能为 None")

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"图表已保存至: {output_path}")
    plt.close(fig)


def plot_multiple_losses(json_paths: List[str], labels: List[str] = None,
                         output_path: str = None, title: str = None, step_range: tuple = None):
    """
    绘制多个 loss_history.json 的对比曲线并保存

    Args:
        json_paths: 多个 JSON 文件路径
        labels: 每条曲线的标签
        output_path: 输出图片路径
        title: 图表标题
        step_range: 步数范围 (min_step, max_step)，None 则使用全部
    """
    fig, ax = plt.subplots(figsize=(14, 7))

    colors = plt.cm.tab10.colors

    for i, json_path in enumerate(json_paths):
        history = load_loss_history(json_path)
        steps = [item['step'] for item in history]
        losses = [item['loss'] for item in history]

        # 过滤步数范围
        if step_range:
            min_step, max_step = step_range
            filtered = [(s, l) for s, l in zip(steps, losses)
                        if min_step <= s <= max_step]
            if filtered:
                steps, losses = zip(*filtered)
                steps = list(steps)
                losses = list(losses)

        label = labels[i] if labels and i < len(labels) else Path(json_path).name

        ax.plot(steps, losses, label=label, alpha=0.7,
                linewidth=1.5, color=colors[i % len(colors)])

    ax.set_xlabel('Step')
    ax.set_ylabel('Loss')
    if title:
        ax.set_title(title)
    elif step_range:
        ax.set_title(f'Training Loss Comparison (Step {step_range[0]}-{step_range[1]})')
    else:
        ax.set_title('Training Loss Comparison')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path is None:
        raise ValueError("output_path 不能为 None")

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"对比图表已保存至: {output_path}")
    plt.close(fig)


def get_default_output_path(json_path: str, suffix: str = '') -> str:
    """
    获取默认输出路径（与 json 同目录）

    Args:
        json_path: JSON 文件路径
        suffix: 文件名后缀

    Returns:
        输出图片路径
    """
    json_path = Path(json_path)
    output_name = f"{json_path.stem}{suffix}.png"
    return str(json_path.parent / output_name)


def main():
    parser = argparse.ArgumentParser(description='绘制训练损失曲线')
    parser.add_argument('json_path', nargs='+', help='loss_history.json 文件路径')
    parser.add_argument('-o', '--output', help='输出图片路径 (默认: 与 json 同目录)')
    parser.add_argument('--no-avg', action='store_true', help='不绘制 avg_loss')
    parser.add_argument('--moving-avg', type=int, default=None, help='移动平均窗口大小')
    parser.add_argument('--title', help='图表标题')
    parser.add_argument('--labels', nargs='+', help='多条曲线的标签 (与 json_path 一一对应)')
    parser.add_argument('--step-range', type=int, nargs=2, default=[20, 2000],
                        help='步数范围 min max (默认: 100 2000)')

    args = parser.parse_args()

    if len(args.json_path) == 1:
        # 单个文件
        history = load_loss_history(args.json_path[0])

        if args.output is None:
            suffix = ''
            if args.step_range:
                suffix = f'_step{args.step_range[0]}-{args.step_range[1]}'
            if args.moving_avg:
                suffix += f'_ma{args.moving_avg}'
            if args.no_avg:
                suffix += '_noavg'
            args.output = get_default_output_path(args.json_path[0], suffix)

        plot_loss(history, output_path=args.output,
                  plot_avg=not args.no_avg,
                  moving_avg_window=args.moving_avg,
                  title=args.title,
                  step_range=tuple(args.step_range) if args.step_range else None)
    else:
        # 多个文件对比
        if args.labels and len(args.labels) != len(args.json_path):
            parser.error("--labels 数量必须与 json_path 数量相同")

        if args.output is None:
            # 使用第一个 json 的目录，文件名为 comparison.png
            output_name = 'comparison.png'
            if args.step_range:
                output_name = f'comparison_step{args.step_range[0]}-{args.step_range[1]}.png'
            args.output = str(Path(args.json_path[0]).parent / output_name)

        plot_multiple_losses(args.json_path, labels=args.labels,
                             output_path=args.output, title=args.title,
                             step_range=tuple(args.step_range) if args.step_range else None)

if __name__ == '__main__':
    main()
