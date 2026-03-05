# Wan2.1-T2V-1.3B-MaskDualFlow Inference Guide

## Overview

This script performs inference with the MaskDualFlow model, which generates both video and mask outputs simultaneously using a dual-branch architecture.

## Key Features

- **Dual-branch generation**: Generates video and mask in parallel
- **Mask latent conditioning**: Optional conditioning using pre-encoded mask latents
- **CSV-based data loading**: Reads video, mask, and prompt from metadata CSV
- **Intermediate results saving**: Optional saving of denoising steps for analysis
- **Flexible scaling**: Separate control over input conditioning and output scaling

## Usage

### Basic Usage (No Conditioning)

```bash
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path /path/to/checkpoint.safetensors \
    --csv_path /path/to/metadata.csv \
    --csv_row 0 \
    --output_prefix output_baseline
```

### With Mask Latent Conditioning

```bash
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path /path/to/checkpoint.safetensors \
    --csv_path /path/to/metadata.csv \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 0.1 \
    --output_prefix output_conditioned
```

### With Intermediate Results Saving

```bash
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --checkpoint_path /path/to/checkpoint.safetensors \
    --csv_path /path/to/metadata.csv \
    --csv_row 0 \
    --experiment_name "debug_run_001" \
    --base_intermediate_dir ./intermediate_results \
    --output_prefix output_debug
```

## Parameter Details

### Input/Output Parameters

- `--checkpoint_path`: Path to trained LoRA checkpoint (.safetensors)
- `--device`: CUDA device (default: "cuda:0")
- `--csv_path`: Path to CSV file with columns: video, mask, prompt
- `--csv_row`: Row index in CSV (0-based, excluding header)
- `--output_prefix`: Prefix for output files (default: "test")

### Mask Conditioning Parameters

#### `--use_mask_latent_cond`
- **Type**: Flag (boolean)
- **Purpose**: Enable mask latent conditioning
- **Behavior**: When enabled, loads the mask from CSV, encodes it to latents, and uses it as initial conditioning instead of pure random noise
- **Use case**: Training with mask conditioning enabled

#### `--mask_latent_cond_scale`
- **Type**: Float
- **Default**: 1.0
- **Range**: 0.0 to 1.0 (typically)
- **Purpose**: Scale the conditioning signal **before** adding noise
- **Applied at**: Input stage (line 367-369 in pipeline)
- **Behavior**:
  - `mask_latent_cond = mask_latent_cond * mask_latent_cond_scale`
  - Then noise is added: `mask_latents = mask_latent_cond + sigma * noise`
- **Use case**: Control the strength of mask conditioning
  - `1.0`: Full conditioning strength (default)
  - `0.1`: Weak conditioning (10% of original signal)
  - `0.0`: No conditioning (equivalent to random noise)

#### `--mask_latent_scale`
- **Type**: Float
- **Default**: None (no scaling)
- **Purpose**: Scale the mask latents **after** denoising, **before** VAE decoding
- **Applied at**: Output stage (line 419-420 in pipeline)
- **Behavior**:
  - `mask_latents = mask_latents * mask_latent_scale`
  - Then VAE decodes to pixel space
- **Use case**: Adjust the intensity of the decoded mask visualization
  - `None` or `1.0`: No scaling (default)
  - `10.0`: Amplify mask by 10x (useful if mask is too dim)
  - `0.1`: Reduce mask by 10x (useful if mask is too bright)

### Generation Parameters

- `--height`: Video height in pixels (default: 480)
- `--width`: Video width in pixels (default: 832)
- `--num_frames`: Number of frames to generate (default: 81)
- `--num_inference_steps`: Number of denoising steps (default: 50)
- `--cfg_scale`: Classifier-free guidance scale (default: 1.0)
- `--seed`: Random seed for reproducibility (default: 0)

### Performance Parameters

- `--use_gradient_checkpointing`: Enable gradient checkpointing (saves memory)
- `--use_gradient_checkpointing_offload`: Enable CPU offload (saves more memory)
- `--tiled`: Use tiled VAE encoding/decoding (default: True)

### Debugging Parameters

- `--experiment_name`: Experiment name for saving intermediate results
  - If empty string (default), intermediate results will NOT be saved
  - If set to any non-empty string, results will be saved to `{base_intermediate_dir}/{experiment_name}/`
- `--base_intermediate_dir`: Base directory for intermediate results (default: "intermediate_results")

## Output Files

The script generates the following outputs:

1. **`{prefix}_video.mp4`**: Generated video (15 fps)
2. **`{prefix}_mask.mp4`**: Generated mask as video (15 fps, RGB format)
3. **`{prefix}_mask_raw.npy`**: Raw mask tensor (3, T, H, W) in range [-1, 1]
4. **`{prefix}_mask_first_frame.png`**: First frame of mask as image

If `--experiment_name` is set (non-empty):
- **`{base_intermediate_dir}/{experiment_name}/saved_data/`**: Pickle files for each denoising step
  - Contains: step, timestep, mask_pred, mask_latents, mask_latent_final
- **`{base_intermediate_dir}/{experiment_name}/visualization/`**: (Reserved for future use)

## Parameter Combinations

### Scenario 1: Baseline (No Conditioning)
```bash
# Pure random noise initialization for mask branch
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --csv_row 0 \
    --output_prefix baseline
```

### Scenario 2: Full Conditioning
```bash
# Use ground truth mask as strong conditioning
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 1.0 \
    --output_prefix full_cond
```

### Scenario 3: Weak Conditioning
```bash
# Use ground truth mask as weak hint (10% strength)
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 0.1 \
    --output_prefix weak_cond
```

### Scenario 4: Conditioning + Output Scaling
```bash
# Weak conditioning + amplify output for better visualization
python Wan2.1-T2V-1.3B-MaskDualFlow.py \
    --csv_row 0 \
    --use_mask_latent_cond \
    --mask_latent_cond_scale 0.1 \
    --mask_latent_scale 10.0 \
    --output_prefix weak_cond_amplified
```

## CSV Format

The CSV file should have the following columns:

```csv
video,mask,prompt
/path/to/video1.mp4,/path/to/mask1.npz,"A person walking in the park"
/path/to/video2.mp4,/path/to/mask2.npz,"A car driving on the highway"
```

- **video**: Path to video file (MP4)
- **mask**: Path to mask file (NPZ format with frame_0, frame_1, ... keys)
- **prompt**: Text prompt describing the video

## Mask File Format

Mask files should be in NPZ format with the following structure:

```python
# Loading mask
data = np.load("mask.npz")
frame_0 = data['frame_0']  # Shape: (H, W), values in [0, 1] or [0, 255]
frame_1 = data['frame_1']
# ... frame_N
```

## Technical Details

### Mask Latent Conditioning Flow

1. **Load mask from NPZ** → (T, H, W) tensor in [0, 1]
2. **Convert to RGB PIL images** → Grayscale to RGB conversion
3. **VAE encode** → (B, C, T, H, W) latent tensor
4. **Apply conditioning scale** → `latents *= mask_latent_cond_scale`
5. **Add noise** → `latents = latents + sigma * noise`
6. **Denoising loop** → Iteratively denoise both video and mask latents
7. **Apply output scale** → `mask_latents *= mask_latent_scale` (if specified)
8. **VAE decode** → (B, 3, T, H, W) pixel space in [-1, 1]

### Parameter Timing

```
Input Stage (Initialization):
  mask_latent_cond_scale ────► Applied here
                                   ↓
                          mask_latent_cond * scale
                                   ↓
                          + sigma * noise
                                   ↓
                          Denoising Loop (50 steps)
                                   ↓
Output Stage (Decoding):
  mask_latent_scale ────────► Applied here
                                   ↓
                          mask_latents * scale
                                   ↓
                          VAE Decode
                                   ↓
                          Final Mask Video
```

## Troubleshooting

### Issue: Mask is too dim in output video
**Solution**: Increase `--mask_latent_scale` (e.g., 10.0)

### Issue: Mask conditioning is too strong
**Solution**: Decrease `--mask_latent_cond_scale` (e.g., 0.1)

### Issue: Out of memory
**Solution**: Enable `--use_gradient_checkpointing` and `--use_gradient_checkpointing_offload`

### Issue: Want to analyze denoising process
**Solution**: Set `--experiment_name "my_debug_run"` and examine pickle files in `intermediate_results/my_debug_run/saved_data/`

## Examples

See `examples/wanvideo/model_inference/` for more example scripts.
