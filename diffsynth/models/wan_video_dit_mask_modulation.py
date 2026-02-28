import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any, Union
from einops import rearrange
from .wan_video_dit import (
    WanModel,
    modulate,
    sinusoidal_embedding_1d,
    rope_apply,
    AttentionModule,
    RMSNorm,
    DiTBlock,
)

try:
    import flash_attn_interface
    FLASH_ATTN_3_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_3_AVAILABLE = False

try:
    import flash_attn
    FLASH_ATTN_2_AVAILABLE = True
except ModuleNotFoundError:
    FLASH_ATTN_2_AVAILABLE = False

try:
    from sageattention import sageattn
    SAGE_ATTN_AVAILABLE = True
except ModuleNotFoundError:
    SAGE_ATTN_AVAILABLE = False


def compute_treg(timestep: torch.Tensor, max_timestep: float = 1000.0) -> torch.Tensor:
    """
    计算时间步修正系数。

    将0-1000的时间步归一化到[-2.5, 2.5]，然后应用sigmoid归一化。
    实现越靠近0的时间步权重越高。

    Args:
        timestep: 时间步张量 (b,) 或 (b, 1)
        max_timestep: 最大时间步，默认为1000

    Returns:
        treg: 时间步修正系数 (b, 1, 1, 1)
    """
    # 归一化到[2.5, -2.5]，这样timestep=0时为2.5（sigmoid后接近1），timestep=1000时为-2.5（sigmoid后接近0）
    timestep_normalized = (1 - timestep / max_timestep) * 5 - 2.5

    # 应用sigmoid归一化
    treg = torch.sigmoid(timestep_normalized)

    # 确保形状适合广播到 (b, n, s, s)
    if treg.dim() == 1:
        treg = treg.unsqueeze(-1)  # (b, 1)
    # 扩展到 (b, 1, 1, 1) 以便广播到注意力权重
    treg = treg.unsqueeze(-1).unsqueeze(-1)  # (b, 1, 1, 1)

    return treg


class MaskModulationSelfAttention(nn.Module):
    """
    带mask调制的Self-attention，始终应用调制。

    与标准SelfAttention的区别：
    1. 始终手动计算注意力权重以应用调制
    2. 支持接收mask patches进行调制
    3. 包含可学习的修正系数和时间步修正
    """

    def __init__(self, dim: int, num_heads: int, eps: float = 1e-6, apply_modulation: bool = True):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.apply_modulation = apply_modulation

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps=eps)
        self.norm_k = RMSNorm(dim, eps=eps)

        self.attn = AttentionModule(self.num_heads)

        # 可学习参数alpha，每个head对应一个值
        # 形状为 (num_heads, 1, 1)，通过relu激活
        self.alpha = nn.Parameter(torch.zeros(num_heads, 1, 1))

    def forward(self, x, freqs, timestep=None, mask_modulation=None):
        """
        Args:
            x: 输入特征 (b, s, d)
            freqs: RoPE频率 (s, 1, d)
            timestep: 时间步张量 (b,) - 用于计算时间步修正
            mask_modulation: Mask调制因子 (b, 1, 1, s) - 紧凑形式，会自动广播

        Returns:
            output: 输出特征 (b, s, d)
            attn_scores: 占位符 (不返回完整scores以节省显存)
        """
        b, s, d = x.shape
        n = self.num_heads
        d_head = self.head_dim
        scale = d_head ** 0.5

        # QKV投影和RoPE
        q = self.norm_q(self.q(x))
        k = self.norm_k(self.k(x))
        v = self.v(x)
        q = rope_apply(q, freqs, n)
        k = rope_apply(k, freqs, n)
        v = rope_apply(v, freqs, n)

        # 分离heads: (b, s, n*d_head) -> (b, n, s, d_head)
        q_reshaped = rearrange(q, "b s (n d_head) -> b n s d_head", n=n)
        k_reshaped = rearrange(k, "b s (n d_head) -> b n s d_head", n=n)
        v_reshaped = rearrange(v, "b s (n d_head) -> b n s d_head", n=n)

        # ⭐ 预先计算调制参数（如果需要）
        if self.apply_modulation and mask_modulation is not None:
            # 不预先扩展alpha，在循环内按需计算
            alpha = torch.relu(self.alpha)  # (n, 1, 1)
            if timestep is not None:
                treg = compute_treg(timestep).detach()  # (b, 1, 1, 1)
            else:
                treg = torch.ones(b, 1, 1, 1, device=x.device, dtype=x.dtype).detach()

        # ⭐ 预先拆分输出投影权重
        # self.o.weight: (d, d) -> (d, n, d_head)
        o_weights = self.o.weight.view(d, n, d_head)

        # 初始化最终输出
        final_output = torch.zeros(b, s, d, device=x.device, dtype=x.dtype)

        # ⭐ 核心优化: 逐Head循环处理
        for i in range(n):
            # 提取当前head的QKV (b, 1, s, d_head)
            q_i = q_reshaped[:, i:i+1, :, :]
            k_i = k_reshaped[:, i:i+1, :, :]
            v_i = v_reshaped[:, i:i+1, :, :]

            # 计算attention weights (b, 1, s, s)
            attn_i = torch.matmul(q_i, k_i.transpose(-2, -1)) / scale

            # 应用mask调制
            if self.apply_modulation and mask_modulation is not None:
                # 当前head的alpha
                alpha_i = alpha[i] * treg  # (b, 1, 1, 1)

                # 计算统计量
                max_i = attn_i.max(dim=-1, keepdim=True)[0].detach()
                min_i = attn_i.min(dim=-1, keepdim=True)[0].detach()

                # 计算target并lerp
                target_i = torch.where(mask_modulation >= 0, max_i, min_i).detach()
                attn_i.lerp_(target_i, alpha_i)

                # 释放临时变量
                del target_i, max_i, min_i

            # Softmax归一化 (b, 1, s, s)
            score_i = F.softmax(attn_i, dim=-1)

            # 计算context (b, 1, s, d_head)
            context_i = torch.matmul(score_i, v_i)

            # ⭐ 关键优化: 直接累加到最终输出，不保存中间结果
            # context_i: (b, 1, s, d_head) -> squeeze -> (b, s, d_head)
            # o_weights[:, i, :]: (d, d_head)
            # 计算: (b, s, d_head) @ (d_head, d) -> (b, s, d)
            final_output += torch.matmul(context_i.squeeze(1), o_weights[:, i, :].t())

            # 显式清理
            del attn_i, score_i, context_i

        # 添加bias
        if self.o.bias is not None:
            final_output += self.o.bias

        # ⭐ 关键: 不返回完整attn_scores，避免显存占用
        dummy_scores = None

        return final_output, dummy_scores


def align_mask_to_attention_global(mask: torch.Tensor, num_heads: int, patch_size: Tuple[int, int, int]) -> torch.Tensor:
    """
    将mask与注意力权重矩阵进行全局对齐（内存优化版本）。

    全局对齐方案：
    1. 接收原始mask (b, 1, F, H, W)
    2. 使用avg_pool3d下采样到 (b, 1, f, h, w)，然后展平到 (b, s)
    3. 返回紧凑形式 (b, 1, 1, s)，利用PyTorch自动广播到 (b, n, s, s)

    Mask值定义：
    - mask > 0: 正区域（被mask标记）
    - mask < 0: 负区域（未被mask标记）

    Args:
        mask: 原始mask (b, 1, F, H, W)
        num_heads: Attention head数量 (用于文档说明，不再需要预先扩展)
        patch_size: Patch大小 (pf, ph, pw) 用于下采样

    Returns:
        aligned_mask: 对齐后的mask (b, 1, 1, s)，可自动广播到 (b, n, s, s)
                      其中aligned_mask[b, 0, 0, j]表示第j个key位置的mask值

    Memory Optimization:
        Original: (b, n, s, s) = 1 × 16 × 32768 × 32768 × 4 bytes = 64 GB
        Optimized: (b, 1, 1, s) = 1 × 1 × 1 × 32768 × 4 bytes = 128 KB
        Savings: 99.9998%
    """
    # 立即detach，确保不追踪梯度（mask不参与反向传播）
    mask = mask.detach()

    # Mask下采样到对应尺寸 (b, 1, F, H, W) -> (b, 1, f, h, w)
    mask_pooled = F.avg_pool3d(mask, kernel_size=patch_size, stride=patch_size)  # (b, 1, f, h, w)

    # 展平到 (b, s)，其中 s = f * h * w
    mask_patches = rearrange(mask_pooled, 'b 1 f h w -> b (f h w)').contiguous()  # (b, s)

    # 只扩展到 (b, 1, 1, s)，而不是 (b, n, s, s)
    # 这个形状可以自动广播到 (b, n, s, s)，但不会实际分配显存
    # PyTorch的广播是零开销的，在需要时才临时扩展
    aligned_mask = mask_patches.unsqueeze(1).unsqueeze(1)  # (b, 1, 1, s)

    return aligned_mask


class WanMaskModulationDiTBlock(DiTBlock):
    """
    支持mask调制的DiT Block。

    与标准DiTBlock的区别：
    1. 使用MaskedSelfAttention替代SelfAttention
    2. 接收已对齐的mask矩阵 (b, n, s, s)
    3. 在self-attention层应用mask调制
    """

    def __init__(self, has_image_input: bool, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        # Call parent init first to set up all the base components
        super().__init__(has_image_input, dim, num_heads, ffn_dim, eps)
        # Replace self_attn with MaskedSelfAttention
        self.self_attn = MaskModulationSelfAttention(dim, num_heads, eps, apply_modulation=True)

    def forward(self, x, context, t_mod, freqs, timestep=None, mask=None):
        """
        Args:
            x: 输入特征 (b, s, d)
            context: 文本context (b, seq_len, d)
            t_mod: 时间调制 (b, 6, d) 或 (b, 6, 1, d)
            freqs: RoPE频率 (s, 1, d)
            timestep: 时间步张量 (b,) - 用于计算时间步修正
            mask: 优化后的mask矩阵 (b, 1, 1, s) - 可选，会自动广播到 (b, n, s, s)
                   - mask > 0: 正区域（被mask标记）
                   - mask < 0: 负区域（未被mask标记）

        Returns:
            x: 输出特征 (b, s, d)
        """
        has_seq = len(t_mod.shape) == 4
        chunk_dim = 2 if has_seq else 1

        # 获取调制参数
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=t_mod.dtype, device=t_mod.device) + t_mod).chunk(6, dim=chunk_dim)
        if has_seq:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
                shift_msa.squeeze(2), scale_msa.squeeze(2), gate_msa.squeeze(2),
                shift_mlp.squeeze(2), scale_mlp.squeeze(2), gate_mlp.squeeze(2),
            )

        # Self-attention with mask modulation
        input_x = modulate(self.norm1(x), shift_msa, scale_msa)

        # 直接使用传入的优化mask (b, 1, 1, s)，会在attention内部自动广播
        attn_output, _ = self.self_attn(input_x, freqs, timestep=timestep, mask_modulation=mask)

        x = self.gate(x, gate_msa, attn_output)
        x = x + self.cross_attn(self.norm3(x), context)
        input_x = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = self.gate(x, gate_mlp, self.ffn(input_x))

        return x


def create_custom_forward(module):
    """创建用于 checkpoint 的 forward 函数"""
    def custom_forward(*inputs):
        return module(*inputs)
    return custom_forward


class WanMaskModulationModel(WanModel):
    """Mask modulation via learnable per-head alpha parameters (Memory Optimized).

    This architecture implements mask-aware attention by modulating attention weights
    based on mask values using learnable alpha parameters per attention head.

    Memory Optimization:
        Mask is kept in compact form (b, 1, 1, s) instead of (b, n, s, s),
        reducing memory usage by 99.99%+ while maintaining identical numerical results.
        PyTorch's automatic broadcasting handles the expansion at zero cost.
    """

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float, num_layers: int, has_image_input: bool, **kwargs):
        # Store these before calling super().__init__()
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.ffn_dim = ffn_dim
        self.eps = eps

        super().__init__(dim=dim, num_heads=num_heads, ffn_dim=ffn_dim, eps=eps, num_layers=num_layers, has_image_input=has_image_input, **kwargs)

        # Replace blocks with WanMaskModulationDiTBlock
        self.blocks = nn.ModuleList([
            WanMaskModulationDiTBlock(has_image_input=has_image_input, dim=dim, num_heads=num_heads, ffn_dim=ffn_dim, eps=eps)
            for _ in range(num_layers)
        ])

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None):
        """Override patchify to return grid size as well"""
        # Get input shape before patchifying

        # Call parent patchify
        x = super().patchify(x, control_camera_latents_input)
        _, _, f, h, w = x.shape

        x = rearrange(x, 'b c f h w -> b (f h w) c')

        return x, (f, h, w)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        timestep: torch.Tensor = None,
        context: torch.Tensor = None,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)

        if self.has_image_input:
            x = torch.cat([x, y], dim=1)  # (b, c_x + c_y, f, h, w)
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        x, (f, h, w) = self.patchify(x)

        # ⭐ 使用优化的mask对齐函数，返回 (b, 1, 1, s) 而不是 (b, n, s, s)
        mask = align_mask_to_attention_global(mask=mask, num_heads=self.num_heads, patch_size=self.patch_size)

        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        for block in self.blocks:
            if self.training and use_gradient_checkpointing:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x, context, t_mod, freqs, timestep, mask,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context, t_mod, freqs, timestep, mask,
                        use_reentrant=False,
                    )
            else:
                x = block(x, context, t_mod, freqs, timestep=timestep, mask=mask)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x

