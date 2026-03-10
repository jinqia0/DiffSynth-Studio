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

# Global checkpoint path for fine-tuned alpha parameters
# Set to None to use base model only, or provide path to trained checkpoint
CHECKPOINT_PATH = "models/train/Wan2.1-T2V-1.3B-MaskModulation_lora/step-1500.safetensors"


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
    Load mask from file (.npy, .npz, .png, .jpg).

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
    elif mask_path.endswith('.npz'):
        # Load npz with frame_xxxxx keys
        data = np.load(mask_path)
        frame_keys = sorted([k for k in data.keys() if k.startswith('frame_')])
        if len(frame_keys) == 0:
            raise ValueError(f"No frame_xxxxx keys found in {mask_path}")

        # Stack frames along time dimension
        frames = []
        for key in frame_keys:
            frame = data[key]
            if frame.max() > 1.0:
                frame = frame / 255.0
            frames.append(frame)
        mask = np.stack(frames, axis=0)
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
            # Repeat or truncate to match num_frames
            if mask.shape[0] < num_frames:
                mask = np.repeat(mask, (num_frames // mask.shape[0]) + 1, axis=0)[:num_frames]
            else:
                mask = mask[:num_frames]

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
    checkpoint_path=CHECKPOINT_PATH,
)

# ============================================================================
# Load mask from data/dataset_mask/metadata.csv
# ============================================================================

# Selected entry from data/dataset_mask/metadata.csv:
# - Video: QnU8nTdKTck-00:06:33.320-00:06:35.400.mp4
# - Prompt: Woman with tiara sharing food
# - Mask: /mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/sam3/full_mask_merged/QnU8nTdKTck-00:06:33.320-00:06:35.400/masks.npz (52 frames, 720x1280)

PROMPT = "In a close-up shot taken at eye level from an over-the-shoulder angle, a woman with long, dark hair adorned with a silver tiara-like accessory and wearing a black garment with a high collar and a red and black patterned scarf around her neck is seen interacting with another person. The woman holds a piece of food in her hand and gradually moves it closer to the other person, maintaining eye contact and a gentle, contented smile with slightly parted lips and a soft gaze. The other person, whose face is not visible, appears to be holding something in their hand, possibly food as well, and is positioned on the left side of the frame, facing the woman. The background is blurred, with hints of greenery suggesting an outdoor setting, and the lighting is soft and natural, highlighting the features of the woman in the tiara. Use a static shot."

NEGATIVE_PROMPT = "overly saturated, overexposed, static, blurry details, subtitles, style, work, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, distorted, disfigured, misshapen limbs, fused fingers, static shot, cluttered background, three legs, many people in background, walking backwards"

# Load mask from npz file (52 frames, will be resized/truncated to 65)
mask = load_mask("/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/sam3/full_mask_merged/QnU8nTdKTck-00:06:33.320-00:06:35.400/masks.npz", height=480, width=832, num_frames=65)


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

save_video(video, "video_QnU8nTdKTck_tiara_food.mp4", fps=15, quality=5)
