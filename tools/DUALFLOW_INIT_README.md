# Dual-Flow Model Initialization

This directory contains tools for initializing `WanMaskModelDualFlow` from standard 30-block `WanModel` checkpoints.

## Overview

The `WanMaskModelDualFlow` architecture implements a dual-stream design with separate branches for video and mask processing. This tool initializes it from a standard Wan2.1-T2V-1.3B checkpoint.

### Architecture Mapping

```
Standard WanModel (30 blocks)          →    WanMaskModelDualFlow (dual-stream)
─────────────────────────────────────       ─────────────────────────────────────

blocks[0:10]                           →    first_video_branch[0:10]  (reuse)
                                       →    first_mask_branch[0:10]   (copy)

blocks[10:20]                          →    shared_blocks[0:10]       (shared)

blocks[20:30]                          →    second_video_branch[0:10] (reuse)
                                       →    second_mask_branch[0:10]  (copy)
```

### Key Features

- **Video Branch**: Directly reuses weights from source model (warm start)
- **Mask Branch**: Independent copy of weights (trainable from initialization)
- **Shared Blocks**: Single set of blocks shared between both streams
- **Preserved Components**: All embeddings, projections, and head layers preserved

## Files

- `init_dualflow_from_standard_dit.py` - Main initialization script
- `test_dualflow_init.py` - Test script to verify initialization
- `DUALFLOW_INIT_README.md` - This documentation

## Usage

### 1. Test the Initialization Logic

First, verify that the initialization logic works correctly:

```bash
cd /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio
python tools/test_dualflow_init.py
```

This will:
- Create test models
- Map parameters from standard to dual-flow
- Verify forward pass works
- Check parameter independence

Expected output:
```
✓ All tests passed!
```

### 2. Initialize from Checkpoint

Once tests pass, initialize your dual-flow model:

```bash
python tools/init_dualflow_from_standard_dit.py \
    --source_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors \
    --output_checkpoint models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors
```

**Parameters:**
- `--source_checkpoint`: Path to standard 30-block checkpoint (required)
- `--output_checkpoint`: Path to save dual-flow checkpoint (required)
- `--first_branch_blocks`: Number of first branch blocks (default: 10)
- `--shared_blocks`: Number of shared blocks (default: 10)
- `--second_branch_blocks`: Number of second branch blocks (default: 10)

### 3. Use the Initialized Model

#### Option A: Load in Python

```python
from diffsynth.models.wan_video_dit_mask_dualflow import WanMaskModelDualFlow
from safetensors.torch import load_file

# Create model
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
)

# Load checkpoint
state_dict = load_file("models/Wan-AI/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors")
model.load_state_dict(state_dict)

# Forward pass
video_pred, mask_pred = model(
    x=video_latent,
    mask=mask_latent,
    timestep=timestep,
    context=text_embeddings,
)
```

#### Option B: Update Model Config

Add to `diffsynth/configs/model_configs.py`:

```python
{
    "model_hash": "your_checkpoint_hash",
    "model_name": "wan_video_dit",
    "model_class": "diffsynth.models.wan_video_dit_mask_dualflow.WanMaskModelDualFlow",
    "extra_kwargs": {
        'has_image_input': False,
        'patch_size': [1, 2, 2],
        'in_dim': 16,
        'dim': 1536,
        'ffn_dim': 8960,
        'freq_dim': 256,
        'text_dim': 4096,
        'out_dim': 16,
        'num_heads': 12,
        'eps': 1e-06,
        'first_branch_blocks': 10,
        'shared_blocks': 10,
        'second_branch_blocks': 10,
    }
}
```

## Architecture Details

### Model Structure

```python
WanMaskModelDualFlow(
    # First independent processing
    first_video_branch: nn.ModuleList[10 x DiTBlock]
    first_mask_branch: nn.ModuleList[10 x DiTBlock]

    # Shared cross-modality interaction
    shared_blocks: nn.ModuleList[10 x DiTBlock]

    # Final independent processing
    second_video_branch: nn.ModuleList[10 x DiTBlock]
    second_mask_branch: nn.ModuleList[10 x DiTBlock]

    # Shared components (from base WanModel)
    patch_embedding: Conv3d
    text_embedding: Sequential
    time_embedding: Sequential
    time_projection: Sequential
    head: Head
)
```

### Forward Pass

```python
def forward(x, mask, timestep, context):
    # Process video
    video = embed(x)
    video = first_video_branch(video)
    video = shared_blocks(video)
    video = second_video_branch(video)
    video_pred = head(video)

    # Process mask
    mask = embed(mask)
    mask = first_mask_branch(mask)
    mask = shared_blocks(mask)  # Same shared blocks
    mask = second_mask_branch(mask)
    mask_pred = head(mask)

    return video_pred, mask_pred
```

## Training Strategies

After initialization, you can train the model with different strategies:

### Strategy 1: Fine-tune Mask Branch Only
```python
# Freeze video branch and shared blocks
for name, param in model.named_parameters():
    if 'mask_branch' not in name:
        param.requires_grad = False
```

### Strategy 2: Fine-tune Both Branches
```python
# All parameters trainable (default)
# Video branch starts from pretrained weights
# Mask branch starts from copied weights
```

### Strategy 3: Freeze Shared, Train Branches
```python
# Freeze shared blocks
for name, param in model.named_parameters():
    if 'shared_blocks' in name:
        param.requires_grad = False
```

## Parameter Count

For Wan2.1-T2V-1.3B configuration:

- **Standard Model**: ~1.3B parameters (30 blocks)
- **Dual-Flow Model**: ~2.0B parameters
  - Video branches: ~650M (reused from standard)
  - Mask branches: ~650M (independent copy)
  - Shared blocks: ~325M
  - Embeddings + Head: ~25M

## Troubleshooting

### Issue: "Expected 30 blocks, found X"
**Solution**: Ensure source checkpoint is from a 30-block model (Wan2.1-T2V-1.3B)

### Issue: "Missing keys" or "Unexpected keys"
**Solution**: Verify model configuration matches source checkpoint architecture

### Issue: Forward pass fails
**Solution**:
1. Run test script first: `python tools/test_dualflow_init.py`
2. Check input shapes match expected dimensions
3. Verify CUDA/device compatibility

### Issue: Out of memory during initialization
**Solution**: Initialization happens on CPU by default. If still OOM, close other processes.

## Citation

If you use this dual-flow architecture, please cite:

```bibtex
@misc{diffsynth-dualflow,
  title={Dual-Flow Architecture for Video-Mask Joint Generation},
  author={DiffSynth-Studio},
  year={2025},
  url={https://github.com/modelscope/DiffSynth-Studio}
}
```

## License

Same as DiffSynth-Studio main repository.
