# Intermediate Results Directory Structure

This document describes the unified directory structure for saving and visualizing training and inference intermediate results.

## Directory Structure

```
intermediate_results/
    {experiment_name}/
        saved_data/      # pkl files with intermediate results
        visualization/   # visualization output (PNG images)
```

### Example Structure

```
intermediate_results/
    training_lora_2/
        saved_data/
            training_data_step_999.0.pkl
            training_data_step_857.5.pkl
            ...
        visualization/
            training_data_step_999.0/
                mask_latents_original/
                    frame_0000.png
                    ...
                mask_latents_noisy/
                mask_latent_pred/
                training_target_mask/
                mask_pred/
            training_data_step_857.5/
                ...
            comparison_grid.png

    inference_loss_0.1/
        saved_data/
            inference_step_0000_timestep_999.0.pkl
            inference_step_0001_timestep_995.9.pkl
            ...
        visualization/
            inference_step_0000_timestep_999.0/
                mask_pred/
                mask_latents/
                mask_latent_final/
            ...
            comparison_grid.png
```

## Configuration

### Training (FlowMatchSFTLossDualFlowWithSave)

```python
from diffsynth.diffusion.loss import FlowMatchSFTLossDualFlowWithSave

# Configure experiment name and enable saving
FlowMatchSFTLossDualFlowWithSave.EXPERIMENT_NAME = "training_lora_2"
FlowMatchSFTLossDualFlowWithSave.SAVE_INTERMEDIATE = True

# Create loss function
loss_fn = FlowMatchSFTLossDualFlowWithSave(save_interval=1)
```

### Inference (WanVideoPipelineDualFlow)

```python
from diffsynth.pipelines.wan_video_dualflow import WanVideoPipelineDualFlow

# Configure experiment name and enable saving
WanVideoPipelineDualFlow.EXPERIMENT_NAME = "inference_loss_0.1"
WanVideoPipelineDualFlow.SAVE_INTERMEDIATE = True

# Create pipeline and run inference
pipe = WanVideoPipelineDualFlow.from_pretrained(...)
video, mask = pipe(prompt="...")
```

## Visualization Scripts

### Training Data Visualization

```bash
# Using new unified structure (recommended)
python tools/visualize_training_data.py \
    --pkl_path intermediate_results/training_lora_2/saved_data

# With custom frame interval
python tools/visualize_training_data.py \
    --pkl_path intermediate_results/training_lora_2/saved_data \
    --frame_interval 5

# With custom output directory
python tools/visualize_training_data.py \
    --pkl_path intermediate_results/training_lora_2/saved_data \
    --output_dir my_output
```

### Inference Data Visualization

```bash
# Using new unified structure (recommended)
python tools/visualize_inference_data.py \
    --pkl_path intermediate_results/inference_loss_0.1/saved_data

# Visualize only comparison steps (default: 0, 10, 20, 30, 40, 49)
python tools/visualize_inference_data.py \
    --pkl_path intermediate_results/inference_loss_0.1/saved_data

# Visualize all denoising steps
python tools/visualize_inference_data.py \
    --pkl_path intermediate_results/inference_loss_0.1/saved_data \
    --visualize_all
```

### Create Comparison from Existing Visualization

```bash
# Using new unified structure
python tools/create_comparison_from_output.py \
    --input_dir intermediate_results/training_lora_2/visualization
```

## Backward Compatibility

The new unified structure supports backward compatibility with the old directory naming:

- Old: `saved_training_data_lora_2` → New: `intermediate_results/training_lora_2/saved_data`
- Old: `saved_inference_data_loss_0.1` → New: `intermediate_results/inference_loss_0.1/saved_data`

The visualization scripts automatically detect both structures and map them appropriately.

## Disabling Saving

To disable saving intermediate results without modifying the code:

### Training
```python
FlowMatchSFTLossDualFlowWithSave.SAVE_INTERMEDIATE = False
```

### Inference
```python
WanVideoPipelineDualFlow.SAVE_INTERMEDIATE = False
```

## Experiment Naming

The `EXPERIMENT_NAME` is a free-form string that identifies your experiment. Use descriptive names:

- `training_lora_2` - LoRA training with 2 epochs
- `inference_loss_0.1` - Inference with loss weight 0.1
- `debug_timestep_sampling` - Debugging timestep sampling
- `test_new_architecture` - Testing new model architecture

## File Formats

### Saved Data (PKL)

Each pkl file contains:
- Training: `step`, `timestep`, `noise_mask`, `mask_latents_original`, `mask_latents_noisy`, `mask_latent_pred`, `training_target_mask`, `mask_pred`
- Inference: `step`, `timestep`, `mask_pred`, `mask_latents`, `mask_latent_final`

### Visualization Output (PNG)

- Individual frames: `{step}/{data_type}/frame_{frame_idx:04d}.png`
- Comparison grid: `comparison_grid.png`
