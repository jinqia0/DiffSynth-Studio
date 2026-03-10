import torch
import torch.nn as nn
from typing import Dict, List, Optional


class AttentionLossCalculator(nn.Module):
    """
    流式计算注意力损失的累加器

    特点：
    - 每层计算完注意力后立即计算loss
    - 累积各层的loss
    - 支持多种loss类型
    - 不采样，使用完整注意力权重
    """

    def __init__(
        self,
        loss_configs: Optional[List[Dict]] = None,
        apply_to_layers: Optional[List[int]] = None,
        normalize_by_layers: bool = True,
    ):
        """
        Args:
            loss_configs: Loss配置列表
                [
                    {'type': 'sparsity', 'weight': 0.1, 'threshold': 0.01},
                    {'type': 'diversity', 'weight': 0.05},
                    {'type': 'mask_alignment', 'weight': 0.5, 'mask': None},
                ]
            apply_to_layers: 应用loss的层索引列表，None表示所有层
            normalize_by_layers: 是否对总loss除以层数
        """
        super().__init__()
        self.loss_configs = loss_configs or []
        self.apply_to_layers = apply_to_layers
        self.normalize_by_layers = normalize_by_layers
        self.num_layers_applied = 0

    def calculate_loss(self, attn_dict: Dict[str, torch.Tensor], layer_idx: int) -> torch.Tensor:
        """
        计算单层的attention loss

        Args:
            attn_dict: 注意力字典，包含 'self' 和 'cross'
                       self: (b, n, s, s) 自注意力权重
                       cross: (b, n, s, ctx_len) 交叉注意力权重
            layer_idx: 当前层的索引

        Returns:
            该层的attention loss标量
        """
        if self.apply_to_layers is not None and layer_idx not in self.apply_to_layers:
            return torch.tensor(0.0, device=next(iter(attn_dict.values())).device)

        # TODO: 实现具体的loss计算
        return torch.tensor(0.0, device=next(iter(attn_dict.values())).device)

    def reset(self):
        """重置计数器"""
        self.num_layers_applied = 0


class MaskAlignmentLoss(nn.Module):
    """
    专门用于mask对齐的loss类

    鼓励注意力权重集中在mask指定的区域
    """

    def __init__(self, weight: float = 1.0, mode: str = 'mask'):
        """
        Args:
            weight: loss权重
            mode: 'mask' 或 'uniform'
                  'mask': 使用归一化mask作为目标
                  'uniform': mask区域内均匀分布
        """
        super().__init__()
        self.weight = weight
        self.mode = mode

    def forward(
        self,
        attn_weights: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            attn_weights: (b, n, s, s) 注意力权重
            mask: (s,) 或 (s, s) mask张量

        Returns:
            loss标量
        """
        # TODO: 实现具体的mask对齐loss
        return torch.tensor(0.0, device=attn_weights.device)
