import torch
import numpy as np
from PIL import Image
from diffsynth.utils.data import save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.core.loader.file import load_state_dict
from diffsynth.models.wan_video_dit_mask_modulation import WanMaskModulationModel


# Wan2.1-T2V-1.3B configuration for WanMaskModulationModel
WAN_MASK_MODULATION_CONFIG = {
    'has_image_input': False,
    'patch_size': [1, 2, 2],
    'in_dim': 16,
    'dim': 1536,
    'ffn_dim': 8960,
    'freq_dim': 256,
    'text_dim': 4096,
    'out_dim': 16,
    'num_heads': 12,
    'num_layers': 30,
    'eps': 1e-06
}


def load_mask_modulation_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda",
    checkpoint_path=None,
):
    """
    Load WanVideoPipeline with WanMaskModulationModel.

    Args:
        torch_dtype: PyTorch data type
        device: Device to use (cuda or cpu)
        checkpoint_path: Path to trained alpha checkpoint

    Returns:
        pipe: Loaded WanVideoPipeline
    """
    # Load pipeline with standard models
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=[
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskModulation_lora/step-1500.safetensors", skip_download=True),
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors", skip_download=True),
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors", skip_download=True),
        ],
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
    )

    # Replace DiT with WanMaskModulationModel
    if not isinstance(pipe.dit, WanMaskModulationModel):
        raise ValueError(f"Expected pipe.dit to be WanMaskModulationModel, but got {type(pipe.dit).__name__}. Please ensure the model is loaded with the correct configuration.")

    # Load trained checkpoint if provided
    if checkpoint_path is not None:
        print(f"Loading checkpoint from {checkpoint_path}...")
        state_dict = load_state_dict(checkpoint_path, torch_dtype=torch_dtype, device=device)
        # Remove potential prefixes
        state_dict = {k.replace("pipe.dit.", ""): v for k, v in state_dict.items()}
        state_dict = {k.replace("dit.", ""): v for k, v in state_dict.items()}
        pipe.dit.load_state_dict(state_dict, strict=False)
        print("Checkpoint loaded successfully")

    return pipe


def load_mask(mask_path, height, width, num_frames):
    """
    Load mask from file (.npy, .png, .jpg).

    Args:
        mask_path: Path to mask file
        height: Target height
        width: Target width
        num_frames: Number of frames

    Returns:
        mask: Mask array of shape (T, H, W), values in [0, 1]
    """
    if mask_path.endswith('.npy'):
        mask = np.load(mask_path)
    else:
        img = Image.open(mask_path).convert('L')
        img = img.resize((width, height), Image.Resampling.LANCZOS)
        mask = np.array(img) / 255.0

    # Ensure shape is (T, H, W)
    if mask.ndim == 2:
        mask = np.stack([mask] * num_frames, axis=0)
    elif mask.ndim == 3:
        if mask.shape[2] in [1, 3, 4]:
            mask = np.mean(mask, axis=2)
            mask = np.stack([mask] * num_frames, axis=0)
        elif mask.shape[0] != num_frames:
            mask = np.repeat(mask, num_frames // mask.shape[0] + 1, axis=0)[:num_frames]

    # Normalize to [0, 1]
    if mask.max() > 1.0:
        mask = mask / 255.0

    # Resize if needed
    if mask.shape[1] != height or mask.shape[2] != width:
        mask_resized = []
        for i in range(mask.shape[0]):
            img = Image.fromarray((mask[i] * 255).astype(np.uint8), mode='L')
            img = img.resize((width, height), Image.Resampling.LANCZOS)
            mask_resized.append(np.array(img) / 255.0)
        mask = np.stack(mask_resized, axis=0)

    return mask.astype(np.float32)


# ============================================================================
# Load pipeline
# ============================================================================

pipe = load_mask_modulation_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda",
    checkpoint_path=None,  # Set path to your trained checkpoint, e.g., "./checkpoints/checkpoint_900.safetensors"
)

# ============================================================================
# Load mask
# ============================================================================

# Example: Load mask from file
mask = load_mask("./mask.npy", height=480, width=832, num_frames=65)

# ============================================================================
# Inference settings
# ============================================================================

PROMPT = "In a medium shot taken from a low angle and front view, a man in a green blazer over a black shirt and glasses, with short hair, stands on the left side of the table. The woman, wearing a black blouse and having long hair, stands on the right side of the table. The table, covered with a white tablecloth, has various items including bottles, a plate with food, and a bowl. The man and woman turn to face each other and begin clapping. They then turn back to face the camera and continue clapping. The woman starts speaking while the man listens attentively. The woman gestures with her hands as she talks, and the man remains attentive. The setting is an indoor studio with large windows revealing a view of greenery outside, and the lighting is bright and natural, coming from the large windows. Use a static shot."

NEGATIVE_PROMPT = "overly saturated, overexposed, static, blurry details, subtitles, style, work, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, distorted, disfigured, misshapen limbs, fused fingers, static shot, cluttered background, three legs, many people in background, walking backwards"


# Text-to-video with mask modulation
video = pipe(
    prompt=PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    input_mask=mask,  # Uncomment and pass your mask here
    height=480,
    width=832,
    num_frames=65,
    num_inference_steps=50,
    cfg_scale=5.0,
    seed=0,
    tiled=True,
)

save_video(video, "video_Wan2.1-T2V-1.3B-MaskModulation.mp4", fps=15, quality=5)
