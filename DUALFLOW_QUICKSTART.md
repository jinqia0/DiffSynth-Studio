# Dual-Flow Model Quick Start Guide

This guide shows you how to initialize and use the `WanMaskModelDualFlow` architecture from a standard Wan2.1-T2V-1.3B checkpoint.

## What is Dual-Flow Architecture?

The dual-flow architecture implements separate processing branches for video and mask generation, with shared blocks for cross-modality interaction. This allows:

- **Specialized processing** for each modality (video vs mask)
- **Efficient parameter sharing** through shared middle blocks
- **Warm start** from pretrained video models
- **Joint predictions** for video-mask generation tasks

## Quick Start (3 Steps)

### Step 1: Visualize the Architecture

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio
python tools/visualize_dualflow_mapping.py
```

This shows you exactly how parameters are mapped from the standard model to dual-flow.

### Step 2: Test the Initialization

```bash
python tools/test_dualflow_init.py
```

This verifies that:
- Models can be created correctly
- Parameters map properly
- Forward pass works
- Mask/video branches are independent

Expected output: `✓ All tests passed!`

### Step 3: Initialize Your Model

```bash
bash tools/init_dualflow.sh
```

Or manually:

```bash
python tools/init_dualflow_from_standard_dit.py \
    --source_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \
    --output_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors
```

## Usage in Code

### Basic Usage

```python
from diffsynth.models.wan_video_dit_mask_dualflow import WanMaskModelDualFlow
from safetensors.torch import load_file
import torch

# 1. Create model
model = WanMaskModelDualFlow(
    has_image_input=False,
    patch_size=[1, 2, 2],
    in_dim=16,
    dim=1536,
    ffn_dim=8960,
    freq_dim=256,
    text_dim=4096,
    out_dim=16,
    num_heads=12,
    eps=1e-06,
    first_branch_blocks=10,
    shared_blocks=10,
    second_branch_blocks=10,
).cuda()

# 2. Load checkpoint
state_dict = load_file("models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors")
model.load_state_dict(state_dict)

# 3. Forward pass
batch_size = 2
video_latent = torch.randn(batch_size, 16, 8, 32, 32).cuda()  # (B, C, F, H, W)
mask_latent = torch.randn(batch_size, 1, 8, 32, 32).cuda()    # (B, 1, F, H, W)
timestep = torch.randint(0, 1000, (batch_size,)).cuda()
text_embeddings = torch.randn(batch_size, 77, 4096).cuda()

video_pred, mask_pred = model(
    x=video_latent,
    mask=mask_latent,
    timestep=timestep,
    context=text_embeddings,
)

print(f"Video prediction: {video_pred.shape}")  # (B, 16, F, H, W)
print(f"Mask prediction: {mask_pred.shape}")    # (B, 1, F, H, W)
```

### Training Example

```python
import torch.optim as optim
from torch.nn import MSELoss

# Setup
optimizer = optim.AdamW(model.parameters(), lr=1e-4)
criterion = MSELoss()

# Training loop
model.train()
for epoch in range(num_epochs):
    for batch in dataloader:
        # Get data
        video_latent = batch['video_latent'].cuda()
        mask_latent = batch['mask_latent'].cuda()
        timestep = batch['timestep'].cuda()
        text_embeddings = batch['text_embeddings'].cuda()

        # Targets (noisy versions)
        video_target = batch['video_target'].cuda()
        mask_target = batch['mask_target'].cuda()

        # Forward
        video_pred, mask_pred = model(
            x=video_latent,
            mask=mask_latent,
            timestep=timestep,
            context=text_embeddings,
        )

        # Loss
        video_loss = criterion(video_pred, video_target)
        mask_loss = criterion(mask_pred, mask_target)
        loss = video_loss + mask_loss

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(f"Loss: {loss.item():.4f} (video: {video_loss.item():.4f}, mask: {mask_loss.item():.4f})")
```

### Fine-tuning Strategies

#### Strategy 1: Mask Branch Only (Recommended for starting)

```python
# Freeze everything except mask branch
for name, param in model.named_parameters():
    if 'mask_branch' not in name:
        param.requires_grad = False

# Only mask branch parameters will be updated
optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
```

#### Strategy 2: Both Branches, Freeze Shared

```python
# Freeze shared blocks and embeddings
for name, param in model.named_parameters():
    if 'shared_blocks' in name or 'embedding' in name:
        param.requires_grad = False

optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)
```

#### Strategy 3: Full Fine-tuning

```python
# All parameters trainable (default)
optimizer = optim.AdamW(model.parameters(), lr=1e-5)  # Lower LR for full fine-tuning
```

## Architecture Details

### Parameter Mapping

```
Standard Model (30 blocks)     →    Dual-Flow Model
─────────────────────────────       ───────────────────────────

blocks[0-9]                    →    first_video_branch[0-9]   (reused)
                               →    first_mask_branch[0-9]    (copied)

blocks[10-19]                  →    shared_blocks[0-9]        (shared)

blocks[20-29]                  →    second_video_branch[0-9]  (reused)
                               →    second_mask_branch[0-9]   (copied)

embeddings, head               →    (reused by both streams)
```

### Model Sizes

- **Standard Wan2.1-T2V-1.3B**: ~1.3B parameters
- **Dual-Flow Model**: ~2.0B parameters
  - Video branches: ~650M (from pretrained)
  - Mask branches: ~650M (independent copy)
  - Shared blocks: ~325M
  - Embeddings/Head: ~25M

## Files Created

```
tools/
├── init_dualflow_from_standard_dit.py  # Main initialization script
├── test_dualflow_init.py               # Test script
├── visualize_dualflow_mapping.py       # Visualization tool
├── init_dualflow.sh                    # Convenience bash script
└── DUALFLOW_INIT_README.md             # Detailed documentation

DUALFLOW_QUICKSTART.md                  # This file
```

## Common Issues

### Issue: "Expected 30 blocks, found X"
**Solution**: Source checkpoint must be from Wan2.1-T2V-1.3B (30 blocks). Check your checkpoint path.

### Issue: Out of memory
**Solution**:
```python
# Use gradient checkpointing
video_pred, mask_pred = model(
    x=video_latent,
    mask=mask_latent,
    timestep=timestep,
    context=text_embeddings,
    use_gradient_checkpointing=True,
)
```

### Issue: Slow training
**Solution**:
1. Use mixed precision training (AMP)
2. Enable gradient checkpointing
3. Reduce batch size
4. Use DeepSpeed for distributed training

## Next Steps

1. **Integrate with your pipeline**: Adapt the code examples above for your training pipeline
2. **Experiment with loss weights**: Try different weights for video vs mask loss
3. **Add conditioning**: Extend the model to accept additional conditioning inputs
4. **Monitor metrics**: Track video quality (FVD) and mask accuracy separately

## Support

For issues or questions:
1. Check `tools/DUALFLOW_INIT_README.md` for detailed documentation
2. Run visualization tool: `python tools/visualize_dualflow_mapping.py`
3. Run tests: `python tools/test_dualflow_init.py`

## References

- Base architecture: `diffsynth/models/wan_video_dit.py`
- Dual-flow implementation: `diffsynth/models/wan_video_dit_mask_dualflow.py`
- Model configs: `diffsynth/configs/model_configs.py`
