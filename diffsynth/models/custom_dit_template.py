"""
自定义 DiT 模型模板

这是一个模板文件，展示了如何创建一个与 DiffSynth-Studio 兼容的自定义 DiT 模型。

使用方法:
1. 复制此文件并重命名 (例如: my_custom_dit.py)
2. 实现 TODO 标记的部分
3. 计算模型 hash: python tools/compute_model_hash.py /path/to/model.safetensors
4. 添加配置到 diffsynth/configs/model_configs.py
5. 在 diffsynth/pipelines/wan_video.py 中添加识别逻辑

参考实现:
- LongCat: diffsynth/models/longcat_video_dit.py
- Wan: diffsynth/models/wan_video_dit.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
from einops import rearrange, repeat
import math


class CustomDiT(nn.Module):
    """
    自定义 DiT 模型

    这个模板展示了一个基础的 DiT 架构，包含:
    - 3D Patch Embedding
    - Timestep Embedding
    - Text Conditioning
    - Transformer Blocks
    - Output Projection

    Args:
        in_channels: 输入通道数（VAE latent channels，通常是 16）
        out_channels: 输出通道数（通常与 in_channels 相同）
        hidden_size: Transformer 隐藏层维度
        depth: Transformer 层数
        num_heads: 多头注意力的头数
        patch_size: 3D patch 大小 (T, H, W)，例如 (1, 2, 2) 表示不压缩时间维度
        caption_channels: 文本特征维度（Wan 使用 4096）
        mlp_ratio: MLP 隐藏层相对于 hidden_size 的倍数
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
        # TODO: 添加你的自定义参数
        # custom_param: int = 0,
    ):
        super().__init__()

        # 保存配置
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.hidden_size = hidden_size
        self.depth = depth
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.caption_channels = caption_channels
        self.mlp_ratio = mlp_ratio

        # TODO: 保存你的自定义参数
        # self.custom_param = custom_param

        # 1. Patch Embedding (将 3D latents 转换为 patch tokens)
        self.patch_embed = PatchEmbed3D(
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dim=hidden_size,
        )

        # 2. Timestep Embedding
        self.time_embed = TimestepEmbedder(
            hidden_size=hidden_size,
            frequency_embedding_size=256,
        )

        # 3. Text Embedding Projection
        self.text_proj = CaptionEmbedder(
            in_channels=caption_channels,
            hidden_size=hidden_size,
        )

        # 4. Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
            )
            for _ in range(depth)
        ])

        # 5. Output Layer
        self.final_layer = FinalLayer(
            hidden_size=hidden_size,
            patch_size=patch_size,
            out_channels=out_channels,
        )

        # TODO: 添加你的自定义模块
        # self.custom_module = ...

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """初始化权重"""
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        # TODO: 添加你需要的额外输入
        # custom_input: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        Forward pass

        Args:
            hidden_states: [B, C, T, H, W] 噪声 latents
            timestep: [B] 或 [B, T] 时间步
            encoder_hidden_states: [B, N, caption_channels] 文本特征
            encoder_attention_mask: [B, N] 文本 attention mask (可选)

        Returns:
            output: [B, C, T, H, W] 预测的噪声
        """
        B, C, T, H, W = hidden_states.shape

        # 1. Patch Embedding
        # [B, C, T, H, W] -> [B, num_patches, hidden_size]
        x = self.patch_embed(hidden_states)
        num_patches = x.shape[1]

        # 计算 patch grid 大小
        T_p, H_p, W_p = self.patch_size
        T_patches = T // T_p
        H_patches = H // H_p
        W_patches = W // W_p

        # 2. Timestep Embedding
        # [B] -> [B, hidden_size]
        if len(timestep.shape) == 1:
            timestep = timestep.unsqueeze(1).expand(-1, T_patches).flatten()
        t_emb = self.time_embed(timestep)  # [B, hidden_size]
        t_emb = t_emb.view(B, -1, self.hidden_size)  # [B, T_patches, hidden_size]

        # 3. Text Embedding
        # [B, N, caption_channels] -> [B, N, hidden_size]
        text_emb = self.text_proj(encoder_hidden_states)

        # 处理 attention mask
        if encoder_attention_mask is not None:
            # 将 mask 为 0 的位置的文本特征置零
            text_emb = text_emb * encoder_attention_mask.unsqueeze(-1)

        # TODO: 处理你的自定义输入
        # if custom_input is not None:
        #     custom_emb = self.custom_module(custom_input)
        #     ...

        # 4. Transformer Blocks
        # 你可以选择不同的方式组合 text 和 patch tokens:
        # 选项 A: 拼接 [text, patches]
        # x = torch.cat([text_emb, x], dim=1)
        # 选项 B: 使用 cross-attention (需要修改 TransformerBlock)
        # 选项 C: 使用 AdaLN 调制 (如 DiT 论文)

        # 这里使用选项 A 作为示例
        x = torch.cat([text_emb, x], dim=1)  # [B, N + num_patches, hidden_size]

        for block in self.blocks:
            x = block(x, t_emb)

        # 提取 patch tokens (去除 text tokens)
        x = x[:, text_emb.shape[1]:, :]  # [B, num_patches, hidden_size]

        # 5. Output Projection
        # [B, num_patches, hidden_size] -> [B, C, T, H, W]
        output = self.final_layer(x, t_emb, (T_patches, H_patches, W_patches))

        return output

    @staticmethod
    def state_dict_converter():
        """
        可选: 如果需要从其他格式转换权重

        Returns:
            CustomDiTStateDictConverter 实例
        """
        return CustomDiTStateDictConverter()


class PatchEmbed3D(nn.Module):
    """3D Patch Embedding"""

    def __init__(
        self,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        in_channels: int = 16,
        embed_dim: int = 4096,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_channels, embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, C, T, H, W]
        Returns:
            [B, num_patches, embed_dim]
        """
        x = self.proj(x)  # [B, embed_dim, T', H', W']
        x = rearrange(x, "B C T H W -> B (T H W) C")
        return x


class TimestepEmbedder(nn.Module):
    """Timestep Embedding (Sinusoidal + MLP)"""

    def __init__(
        self,
        hidden_size: int = 4096,
        frequency_embedding_size: int = 256,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        Args:
            t: [N] tensor of N indices
            dim: dimension of the output
        Returns:
            [N, dim] tensor
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [B] or [B*T]
        Returns:
            [B, hidden_size] or [B*T, hidden_size]
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class CaptionEmbedder(nn.Module):
    """Text Caption Embedding"""

    def __init__(self, in_channels: int = 4096, hidden_size: int = 4096):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_channels, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, caption: torch.Tensor) -> torch.Tensor:
        """
        Args:
            caption: [B, N, in_channels]
        Returns:
            [B, N, hidden_size]
        """
        return self.proj(caption)


class TransformerBlock(nn.Module):
    """Transformer Block with Self-Attention and MLP"""

    def __init__(
        self,
        hidden_size: int = 4096,
        num_heads: int = 32,
        mlp_ratio: int = 4,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True
        )
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * mlp_ratio),
            nn.GELU(),
            nn.Linear(hidden_size * mlp_ratio, hidden_size),
        )

        # TODO: 如果需要 AdaLN 调制，添加相应模块
        # self.adaLN_modulation = nn.Sequential(
        #     nn.SiLU(),
        #     nn.Linear(hidden_size, 6 * hidden_size),
        # )

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, hidden_size]
            t_emb: [B, T_patches, hidden_size] timestep embedding
        Returns:
            [B, N, hidden_size]
        """
        # TODO: 如果使用 AdaLN，在这里应用调制
        # shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
        #     self.adaLN_modulation(t_emb).chunk(6, dim=-1)

        # Self-Attention
        x = x + self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0]

        # MLP
        x = x + self.mlp(self.norm2(x))

        return x


class FinalLayer(nn.Module):
    """Output Layer"""

    def __init__(
        self,
        hidden_size: int = 4096,
        patch_size: Tuple[int, int, int] = (1, 2, 2),
        out_channels: int = 16,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=1e-6)
        self.patch_size = patch_size
        self.out_channels = out_channels
        patch_dim = patch_size[0] * patch_size[1] * patch_size[2] * out_channels
        self.linear = nn.Linear(hidden_size, patch_dim)

    def forward(
        self,
        x: torch.Tensor,
        t_emb: torch.Tensor,
        grid_size: Tuple[int, int, int]
    ) -> torch.Tensor:
        """
        Args:
            x: [B, num_patches, hidden_size]
            t_emb: [B, T_patches, hidden_size]
            grid_size: (T_patches, H_patches, W_patches)
        Returns:
            [B, out_channels, T, H, W]
        """
        x = self.norm(x)
        x = self.linear(x)

        # Unpatchify
        T_p, H_p, W_p = self.patch_size
        T_patches, H_patches, W_patches = grid_size
        x = rearrange(
            x,
            "B (T H W) (Tp Hp Wp C) -> B C (T Tp) (H Hp) (W Wp)",
            T=T_patches, H=H_patches, W=W_patches,
            Tp=T_p, Hp=H_p, Wp=W_p,
            C=self.out_channels,
        )

        return x


class CustomDiTStateDictConverter:
    """
    可选: State Dict 转换器

    用于从其他格式（如 Diffusers、CivitAI）转换权重
    """

    def __init__(self):
        # TODO: 定义键名映射
        self.key_mapping = {
            # 示例: Diffusers -> DiffSynth
            # "model.patch_embed.proj.weight": "patch_embed.proj.weight",
            # "model.patch_embed.proj.bias": "patch_embed.proj.bias",
        }

    def from_diffusers(self, state_dict: dict) -> dict:
        """
        从 Diffusers 格式转换

        Args:
            state_dict: 原始 state dict

        Returns:
            转换后的 state dict
        """
        # TODO: 实现转换逻辑
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = self.key_mapping.get(key, key)
            new_state_dict[new_key] = value
        return new_state_dict

    def from_civitai(self, state_dict: dict) -> dict:
        """
        从 CivitAI 格式转换

        Args:
            state_dict: 原始 state dict

        Returns:
            转换后的 state dict
        """
        # TODO: 实现转换逻辑
        # 通常需要去除前缀
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("model.diffusion_model."):
                new_key = key.replace("model.diffusion_model.", "")
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        return new_state_dict


# TODO: 添加单元测试
if __name__ == "__main__":
    """简单的单元测试"""
    print("测试 CustomDiT 模型...")

    # 创建模型
    model = CustomDiT(
        in_channels=16,
        out_channels=16,
        hidden_size=1024,  # 使用较小的尺寸进行测试
        depth=4,
        num_heads=16,
        patch_size=(1, 2, 2),
        caption_channels=4096,
    )

    print(f"✓ 模型创建成功")
    print(f"  参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    # 测试 forward
    B, C, T, H, W = 1, 16, 17, 60, 104
    hidden_states = torch.randn(B, C, T, H, W)
    timestep = torch.tensor([500])
    encoder_hidden_states = torch.randn(B, 256, 4096)

    with torch.no_grad():
        output = model(hidden_states, timestep, encoder_hidden_states)

    print(f"✓ Forward pass 成功")
    print(f"  输入形状: {hidden_states.shape}")
    print(f"  输出形状: {output.shape}")
    print(f"  输出范围: [{output.min():.4f}, {output.max():.4f}]")

    assert output.shape == hidden_states.shape, "输出形状不匹配!"
    print(f"✓ 所有测试通过!")
