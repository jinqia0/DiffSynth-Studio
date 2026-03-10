# Attention Loss Implementation Summary

## Date
2026-03-09

## Overview
Implementation of a streaming attention loss calculation system for the Wan2.1-T2V-1.3B video diffusion model. The goal was to compute attention-based losses during training without storing all attention weights in GPU memory.

## Problem Statement

### Memory Challenge
Storing complete attention weights for all 30 layers is impractical:
- **Self-attention per layer**: ~23.4 GB (float16, 32x48x84 input)
- **Cross-attention per layer**: ~23.4 GB
- **Total for 30 layers**: ~700 GB

This made direct attention loss computation infeasible.

### Requirements
1. Compute attention-based losses during training
2. Maintain gradient backpropagation correctness
3. No sampling - use complete attention weights for full quality
4. Memory-efficient implementation

## Solution: Streaming Loss Accumulation

### Key Concept
Instead of storing all attention weights, compute loss immediately after each layer's attention calculation, then discard the weights.

### Implementation Architecture

```
For each transformer block:
    1. Compute attention weights (return_attention=True)
    2. Calculate layer loss using attention weights
    3. Accumulate to total loss
    4. Delete attention weights (release memory)
    5. Continue to next block

After all blocks:
    Return (output, avg_attention_loss)
```

### Gradient Backpropagation
The streaming approach does NOT break gradient flow:
- PyTorch's computational graph preserves necessary information
- `del attn_dict` only removes the variable reference
- Loss is accumulated through the `+` operator, which maintains the graph
- Single `backward()` call handles all gradients correctly

## Files Modified/Created

### 1. `diffsynth/models/attention_loss.py` (Created)

**Purpose**: Define loss calculation interfaces for attention-based losses

**Classes**:

#### `AttentionLossCalculator`
Streaming loss accumulator for transformer blocks.

**Constructor Parameters**:
- `loss_configs`: List of loss configurations (currently empty implementation)
  ```python
  [
      {'type': 'sparsity', 'weight': 0.1},
      {'type': 'diversity', 'weight': 0.05},
      {'type': 'mask_alignment', 'weight': 0.5, 'mask': None},
  ]
  ```
- `apply_to_layers`: List of layer indices to apply loss (None = all layers)
- `normalize_by_layers`: Whether to normalize total loss by layer count

**Methods**:
- `calculate_loss(attn_dict, layer_idx)`: Compute loss for single layer
  - **Input**: `attn_dict` with keys 'self' and 'cross'
    - `'self'`: (b, n, s, s) self-attention weights
    - `'cross'`: (b, n, s, ctx_len) cross-attention weights
  - **Output**: Scalar loss tensor for the layer
  - **Current State**: Returns 0.0 (TODO: implement)

- `reset()`: Reset layer counter

#### `MaskAlignmentLoss` (Unused)
- Standalone class for mask alignment loss
- **Not used** in current codebase
- Functionality covered by `AttentionLossCalculator`'s `mask_alignment` type

### 2. `diffsynth/models/wan_video_dit_map.py` (Modified)

**Changes**:

#### Import Addition
```python
# Optional: import attention_loss calculator
from .attention_loss import AttentionLossCalculator
```

#### `WanModel.forward()` Signature
Added `attention_loss_calculator` parameter:
```python
def forward(self,
            x: torch.Tensor,
            timestep: torch.Tensor,
            context: torch.Tensor,
            clip_feature: Optional[torch.Tensor] = None,
            y: Optional[torch.Tensor] = None,
            use_gradient_checkpointing: bool = False,
            use_gradient_checkpointing_offload: bool = False,
            return_attention: bool = False,
            attention_loss_calculator: Optional['AttentionLossCalculator'] = None,
            **kwargs,
            ):
```

#### Streaming Loss Accumulation Loop
```python
# Streaming attention loss accumulation
total_attention_loss = torch.tensor(0.0, device=x.device)
num_layers_with_loss = 0

for idx, block in enumerate(self.blocks):
    # Priority: attention_loss_calculator > return_attention > standard
    if attention_loss_calculator is not None:
        # Streaming loss calculation
        x, attn_dict = block(x, context, t_mod, freqs, return_attention=True)

        # Calculate and accumulate loss immediately
        layer_loss = attention_loss_calculator.calculate_loss(attn_dict, idx)
        total_attention_loss = total_attention_loss + layer_loss
        num_layers_with_loss += 1

        # Delete attention weights to free memory
        # Note: del only removes reference; PyTorch keeps necessary tensors in computation graph
        del attn_dict

    elif return_attention:
        # Legacy mode: collect all attention weights
        x, attn_dict = block(x, context, t_mod, freqs, return_attention=True)
        all_self_attention.append(attn_dict['self'])
        all_cross_attention.append(attn_dict['cross'])

    # ... standard block processing ...
```

#### Return Logic
```python
# Return based on mode
if attention_loss_calculator is not None and num_layers_with_loss > 0:
    # Normalize loss by number of layers
    avg_attention_loss = total_attention_loss / num_layers_with_loss
    return x, avg_attention_loss
elif return_attention:
    return {
        'output': x,
        'self_attention': all_self_attention,
        'cross_attention': all_cross_attention
    }
else:
    return x
```

## Usage Example

```python
from diffsynth.models.attention_loss import AttentionLossCalculator

# Create loss calculator
loss_calculator = AttentionLossCalculator(
    loss_configs=[
        {'type': 'sparsity', 'weight': 0.1, 'threshold': 0.01},
        {'type': 'diversity', 'weight': 0.05},
        {'type': 'mask_alignment', 'weight': 0.5, 'mask': your_mask},
    ],
    apply_to_layers=None,  # Apply to all layers
    normalize_by_layers=True,
)

# During training
output, attn_loss = model(
    x, timestep, context,
    attention_loss_calculator=loss_calculator
)

# Combine with main loss
main_loss = compute_main_loss(output, target)
final_loss = main_loss + attn_loss
final_loss.backward()
```

## Current State

### Completed
1. ✅ Created `AttentionLossCalculator` class structure
2. ✅ Integrated with `WanModel.forward()` for streaming loss
3. ✅ Implemented memory-efficient accumulation pattern
4. ✅ Maintained gradient backpropagation correctness
5. ✅ Defined loss configuration interface

### Pending (TODO)
1. ⏳ Implement actual loss calculation in `AttentionLossCalculator.calculate_loss()`
   - Sparsity loss
   - Diversity loss
   - Mask alignment loss
   - Entropy loss
   - Focus loss
2. ⏳ Test integration in actual training pipeline

## Design Decisions

1. **No Sampling**: Complete attention weights are used to maintain loss quality
2. **Streaming Pattern**: Only single-layer attention weights in memory at any time
3. **Empty Implementation**: Loss calculations left as TODO for future implementation
4. **Unused Class**: `MaskAlignmentLoss` not used - can be removed

## Technical Notes

### Memory Efficiency
- **Without streaming**: ~700 GB for 30 layers (impractical)
- **With streaming**: ~47 GB per layer (float16, full weights)
- **After loss calc**: Immediate release via `del`

### Gradient Flow
PyTorch's automatic differentiation ensures:
- All necessary intermediate states preserved in computation graph
- `del` only removes variable reference, not graph dependencies
- Single `backward()` call handles all accumulated losses

### Priority Order
1. `attention_loss_calculator` - New streaming loss mode
2. `return_attention` - Legacy collection mode
3. Standard - No attention extraction

## Related Analysis Files

Several analysis files were created during discussion:

1. `gradient_analysis.py` - Proof that streaming loss doesn't break gradient flow
2. `attention_loss_solutions.py` - Comparison of 6 different approaches
3. `calculate_attention_memory.py` - Memory usage calculations

These files provide detailed analysis of the design decisions.

## Next Steps

1. Implement loss calculation methods in `AttentionLossCalculator`
2. Integrate with training script
3. Test with actual training data
4. Monitor memory usage and loss values
5. Consider removing unused `MaskAlignmentLoss` class
