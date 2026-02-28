import torch
import numpy as np
from PIL import Image
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video_dualflow import WanVideoPipelineDualFlow, ModelConfig
from diffsynth.models.wan_video_dit_mask_dualflow import WanMaskModelDualFlow
from peft import LoraConfig, inject_adapter_in_model
from diffsynth.core.loader.file import load_state_dict


def load_mask_dualflow_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda",
    checkpoint_path=None,
    lora_rank=32,
    lora_target_modules=r"(first|second)_mask_branch\.\d+\.(self_attn|cross_attn)\.(q|k|v|o)|(first|second)_mask_branch\.\d+\.ffn\.(0|2)",
):
    """Load WanVideoPipelineDualFlow with WanMaskModelDualFlow and optional LoRA checkpoint.

    Args:
        torch_dtype: PyTorch data type
        device: Device to use (cuda or cpu)
        checkpoint_path: Path to trained LoRA checkpoint
        lora_rank: LoRA rank (must match training config, default: 32)
        lora_target_modules: Target modules for LoRA. Default is regex for mask branch
                            (matches training: --lora_target_modules "...")

    Returns:
        pipe: Loaded WanVideoPipelineDualFlow
    """
    # Path to pretrained DiT model
    dit_pretrained_path = "/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/WanMask/Wan2.1-T2V-1.3B-DualFlow/diffusion_pytorch_model.safetensors"

    # Load pretrained state dict
    print(f"Loading pretrained DiT weights from {dit_pretrained_path}...")
    pretrained_state_dict = load_state_dict(dit_pretrained_path, torch_dtype=torch_dtype, device=device)
    print(f"Pretrained state dict loaded: {len(pretrained_state_dict)} keys")

    # Load pipeline without DiT weights
    print("\nLoading pipeline components...")
    pipe = WanVideoPipelineDualFlow.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=[
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors", skip_download=True),
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors", skip_download=True),
        ],
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
    )

    # Create and load DiT model
    print("\nCreating DiT model...")
    dit_config = {
        "has_image_input": False,
        "patch_size": [1, 2, 2],
        "in_dim": 16,
        "dim": 1536,
        "ffn_dim": 8960,
        "freq_dim": 256,
        "text_dim": 4096,
        "out_dim": 16,
        "num_heads": 12,
        "num_layers": 30,
        "eps": 1e-06,
        "first_branch_blocks": 10,
        "shared_blocks": 10,
        "second_branch_blocks": 10,
    }

    dit = WanMaskModelDualFlow(**dit_config)
    dit = dit.to(dtype=torch_dtype, device=device)
    dit.eval()

    # Load pretrained weights
    missing, unexpected = dit.load_state_dict(pretrained_state_dict, strict=False)
    print(f"DiT pretrained weights loaded: {len(pretrained_state_dict) - len(missing)} keys")

    # Load LoRA checkpoint if provided
    if checkpoint_path is not None:
        print(f"\nLoading LoRA checkpoint from {checkpoint_path}...")
        print(f"Target modules: {lora_target_modules}")

        # Inject LoRA adapters
        print(f"Injecting LoRA adapters (rank={lora_rank})...")
        lora_config = LoraConfig(
            r=lora_rank,
            lora_alpha=lora_rank,
            target_modules=lora_target_modules,
        )
        dit = inject_adapter_in_model(lora_config, dit)
        print("LoRA adapters injected successfully")

        # Load LoRA weights
        print("Loading LoRA weights...")
        lora_state_dict = load_state_dict(checkpoint_path, torch_dtype=torch_dtype, device=device)
        load_result = dit.load_state_dict(lora_state_dict, strict=False)
        print(f"LoRA checkpoint loaded: {len(lora_state_dict)} keys")
        if len(load_result[1]) > 0:
            print(f"Warning, unexpected keys: {load_result[1][:10]}")

    # Replace pipe.dit
    pipe.dit = dit

    # Verify DiT type
    if not isinstance(pipe.dit, WanMaskModelDualFlow):
        raise ValueError(f"Expected pipe.dit to be WanMaskModelDualFlow")

    return pipe


# ============================================================================
# Load pipeline
# ============================================================================
checkpoint_path = "/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskDualFlow_lora-new/step-2400.safetensors"

pipe = load_mask_dualflow_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda:0",
    checkpoint_path=checkpoint_path,
)

# ============================================================================
# Inference settings
# ============================================================================
PROMPT = "In a medium shot taken from a low angle and front view, a man in a green blazer over a black shirt and glasses, with short hair, stands on the left side of the table. The woman, wearing a black blouse and having long hair, stands on the right side of the table. The table, covered with a white tablecloth, has various items including bottles, a plate with food, and a bowl. The man and woman turn to face each other and begin clapping. They then turn back to face the camera and continue clapping. The woman starts speaking while the man listens attentively. The woman gestures with her hands as she talks, and the man remains attentive. The setting is an indoor studio with large windows revealing a view of greenery outside, and the lighting is bright and natural, coming from the large windows. Use a static shot."

NEGATIVE_PROMPT = "overly saturated, overexposed, static, blurry details, subtitles, style, work, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, distorted, disfigured, misshapen limbs, fused fingers, static shot, cluttered background, three legs, many people in background, walking backwards"

# Inference
video, mask_output = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    height=480,
    width=832,
    num_frames=65,
    num_inference_steps=50,
    cfg_scale=5.0,
    seed=0,
    tiled=True,
    use_gradient_checkpointing=True,
    use_gradient_checkpointing_offload=True,
    mask_only=False,
)

# ============================================================================
# Save outputs
# ============================================================================
print("\nSaving outputs...")

# Save video
video_frames = video.float().permute(1, 2, 3, 0).cpu().numpy()  # (C,T,H,W) -> (T,H,W,C)
video_frames = ((video_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
save_video(video_frames, "video_Wan2.1-T2V-1.3B-MaskDualFlow.mp4", fps=15, quality=5)
print(f"Video saved: video_Wan2.1-T2V-1.3B-MaskDualFlow.mp4")

# Save mask video
# Save raw mask_output for debugging in case video saving fails
print(f"mask_output shape: {mask_output.shape}, dtype: {mask_output.dtype}")
np.save("mask_output_raw.npy", mask_output.cpu().float().numpy())
print(f"Raw mask saved: mask_output_raw.npy (shape: {mask_output.shape})")
# mask is now (3, T, H, W), permute to (T, H, W, 3) for video saving (same as video)
mask_frames = mask_output.permute(1, 2, 3, 0).float().cpu().numpy()
mask_frames = ((mask_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
save_video(mask_frames, "mask_Wan2.1-T2V-1.3B-MaskDualFlow.mp4", fps=15, quality=5)
print(f"Mask saved: mask_Wan2.1-T2V-1.3B-MaskDualFlow.mp4")

# Save first frame mask (now RGB format: 3, T, H, W -> select frame at index 1 -> 3, H, W)
mask_first_frame = ((mask_output[:, 0, :, :].cpu().float().permute(1, 2, 0) + 1) * 127.5).clip(0, 255).numpy().astype(np.uint8)
Image.fromarray(mask_first_frame).save("mask_first_frame_Wan2.1-T2V-1.3B-MaskDualFlow.png")
print(f"First frame mask saved: mask_first_frame_Wan2.1-T2V-1.3B-MaskDualFlow.png")

print("\nDone!")
