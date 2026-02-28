import torch
import torch.nn as nn
from typing import Tuple, Optional, List, Dict, Any, Union
from einops import rearrange
from .wan_video_dit import WanModel, DiTBlock, sinusoidal_embedding_1d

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


def create_custom_forward(module):
    def custom_forward(*inputs):
        return module(*inputs)
    return custom_forward


class WanMaskModelDualFlow(WanModel):
    """Dual-stream mask architecture with separate branches.

    This architecture implements separate processing branches for video and mask,
    with shared blocks in the middle for cross-modality interaction.
    """

    def __init__(
        self,
        ffn_dim: int,
        eps: float,
        num_heads: int,
        first_branch_blocks: int = 10,
        shared_blocks: int = 10,
        second_branch_blocks: int = 10,
        **kwargs
    ):
        super().__init__(ffn_dim=ffn_dim, num_heads=num_heads, eps=eps, **kwargs)
        self.ffn_dim = ffn_dim
        self.eps = eps
        self.num_heads = num_heads

        self.blocks = None

        self.first_branch_blocks = first_branch_blocks
        self.shared_blocks_count = shared_blocks
        self.second_branch_blocks = second_branch_blocks

        self.first_video_branch, self.first_mask_branch = [
            self._make_block_list(first_branch_blocks) for _ in range(2)
        ]
        self.shared_blocks = self._make_block_list(shared_blocks)
        self.second_video_branch, self.second_mask_branch = [
            self._make_block_list(second_branch_blocks) for _ in range(2)
        ]

    def _make_block_list(self, num_blocks: int) -> nn.ModuleList:
        return nn.ModuleList([
            DiTBlock(self.has_image_input, self.dim, self.num_heads, self.ffn_dim, self.eps)
            for _ in range(num_blocks)
        ])
    
    def _dit_blocks_call(
            self,
            x: torch.Tensor,
            blocks: nn.ModuleList,
            context: torch.Tensor,
            t_mod: torch.Tensor,
            freqs: torch.Tensor,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False
        ):
        use_ckpt = self.training and use_gradient_checkpointing
        for block in blocks:
            if use_ckpt:
                if use_gradient_checkpointing_offload:
                    with torch.autograd.graph.save_on_cpu():
                        x = torch.utils.checkpoint.checkpoint(
                            create_custom_forward(block),
                            x, context, t_mod, freqs,
                            use_reentrant=False,
                        )
                else:
                    x = torch.utils.checkpoint.checkpoint(
                        create_custom_forward(block),
                        x, context, t_mod, freqs,
                        use_reentrant=False,
                    )
            else:
                x = block(x, context, t_mod, freqs)
        return x

    def patchify(self, x: torch.Tensor, control_camera_latents_input: Optional[torch.Tensor] = None):
        """Override patchify to return grid size as well"""
        # Get input shape before patchifying

        # Call parent patchify
        x = super().patchify(x, control_camera_latents_input)
        _, _, f, h, w = x.shape

        x = rearrange(x, 'b c f h w -> b (f h w) c')

        return x, (f, h, w)

    def forward_video(
            self,
            x: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            clip_feature: torch.Tensor = None,
            y: torch.Tensor = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            **kwargs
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

        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        # Merge all video branches into single call
        video_blocks = nn.Sequential(
            *self.first_video_branch,
            *self.shared_blocks,
            *self.second_video_branch
        )
        x = self._dit_blocks_call(x, video_blocks, context, t_mod, freqs,
                                   use_gradient_checkpointing, use_gradient_checkpointing_offload)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x

    def forward_mask(
            self,
            x: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            clip_feature: torch.Tensor = None,
            y: torch.Tensor = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            **kwargs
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

        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1)
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        # Merge all mask branches into single call
        mask_blocks = nn.Sequential(
            *self.first_mask_branch,
            *self.shared_blocks,
            *self.second_mask_branch
        )
        x = self._dit_blocks_call(x, mask_blocks, context, t_mod, freqs,
                                   use_gradient_checkpointing, use_gradient_checkpointing_offload)

        x = self.head(x, t)
        x = self.unpatchify(x, (f, h, w))
        return x

    def forward(
            self,
            x: torch.Tensor,
            mask_latents: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            clip_feature: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            **kwargs
        ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Process video and mask through dual branches.

        Args:
            x: Latent video (b, c, f, h, w). If None, skip video branch.
            mask_latents: Mask latents (b, 1, f, h, w)
            timestep: Diffusion timestep
            context: Text embeddings
            clip_feature: CLIP image features (optional)
            y: Additional conditioning (optional)

        Returns:
            Tuple of (video_pred, mask_pred). video_pred is None when x is None.
        """
        if x is None:
            # Only compute mask branch for training efficiency
            mask_pred = self.forward_mask(
                mask_latents, timestep, context, clip_feature, y,
                use_gradient_checkpointing, use_gradient_checkpointing_offload, **kwargs
            )
            return None, mask_pred

        video_pred = self.forward_video(
            x, timestep, context, clip_feature, y,
            use_gradient_checkpointing, use_gradient_checkpointing_offload, **kwargs
        )
        mask_pred = self.forward_mask(
            mask_latents, timestep, context, clip_feature, y,
            use_gradient_checkpointing, use_gradient_checkpointing_offload, **kwargs
        )
        return video_pred, mask_pred