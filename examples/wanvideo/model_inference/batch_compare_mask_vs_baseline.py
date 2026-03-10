import torch
import numpy as np
from PIL import Image
import csv
import argparse
import os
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

# Negative prompt for all generations
NEGATIVE_PROMPT = "overly saturated, overexposed, static, blurry details, subtitles, style, work, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, distorted, disfigured, misshapen limbs, fused fingers, static shot, cluttered background, three legs, many people in background, walking backwards"


def load_mask_modulation_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda",
    full_mask_model_path="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskModulation_lora/full-step-1500.safetensors",
):
    """Load WanVideoPipeline with WanMaskModulationModel (merged full model)."""
    # Load pipeline with standard models
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=[
            ModelConfig(path=full_mask_model_path, skip_download=True),
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/Wan2.1_VAE.safetensors", skip_download=True),
            ModelConfig(path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/DiffSynth-Studio/Wan-Series-Converted-Safetensors/models_t5_umt5-xxl-enc-bf16.safetensors", skip_download=True),
        ],
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
    )

    # Replace DiT with WanMaskModulationModel
    if not isinstance(pipe.dit, WanMaskModulationModel):
        raise ValueError(f"Expected pipe.dit to be WanMaskModulationModel, but got {type(pipe.dit).__name__}.")

    return pipe


def load_baseline_pipeline(
    torch_dtype=torch.bfloat16,
    device="cuda",
    base_model_path="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/Wan-AI/Wan2.1-T2V-1.3B",
):
    """Load standard WanVideoPipeline without mask modulation from local path."""
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch_dtype,
        device=device,
        model_configs=[
            ModelConfig(path=os.path.join(base_model_path, "diffusion_pytorch_model.safetensors"), skip_download=True),
            ModelConfig(path=os.path.join(base_model_path, "models_t5_umt5-xxl-enc-bf16.pth"), skip_download=True),
            ModelConfig(path=os.path.join(base_model_path, "Wan2.1_VAE.pth"), skip_download=True),
        ],
        tokenizer_config=ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/"),
    )
    return pipe


def load_mask(mask_path, height, width, num_frames):
    """Load mask from file (.npy, .npz, .png, .jpg)."""
    if mask_path.endswith('.npy'):
        mask = np.load(mask_path)
    elif mask_path.endswith('.npz'):
        data = np.load(mask_path)
        frame_keys = sorted([k for k in data.keys() if k.startswith('frame_')])
        if len(frame_keys) == 0:
            raise ValueError(f"No frame_xxxxx keys found in {mask_path}")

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


def load_metadata_csv(csv_path, num_samples=20):
    """Load metadata from CSV and return selected samples."""
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if num_samples > len(rows):
        print(f"Warning: Requested {num_samples} samples but CSV has only {len(rows)} rows")
        num_samples = len(rows)

    return rows[:num_samples]


def parse_args():
    parser = argparse.ArgumentParser(description="Batch comparison: Mask Modulation vs Baseline")
    parser.add_argument("--csv_path", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/data/dataset_mask/metadata.csv",
                        help="Path to CSV file with video, mask, and prompt columns")
    parser.add_argument("--num_samples", type=int, default=20,
                        help="Number of samples to process")
    parser.add_argument("--full_mask_model_path", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskModulation_lora/full-step-1500.safetensors",
                        help="Path to LoRA checkpoint for mask modulation")
    parser.add_argument("--base_model_path", type=str,
                        default="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/Wan-AI/Wan2.1-T2V-1.3B",
                        help="Path to base Wan2.1-T2V-1.3B model for baseline")
    parser.add_argument("--output_dir", type=str, default="output_comparison",
                        help="Output directory for generated videos")
    parser.add_argument("--height", type=int, default=480, help="Video height")
    parser.add_argument("--width", type=int, default=832, help="Video width")
    parser.add_argument("--num_frames", type=int, default=65, help="Number of frames")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--cfg_scale", type=float, default=5.0, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use")
    parser.add_argument("--baseline_only", action="store_true",
                        help="Only generate baseline (no mask modulation) versions")
    parser.add_argument("--mask_only", action="store_true",
                        help="Only generate mask modulation versions")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load metadata
    print(f"Loading {args.num_samples} samples from CSV...")
    samples = load_metadata_csv(args.csv_path, args.num_samples)
    print(f"Loaded {len(samples)} samples")

    # ============================================================================
    # Load pipelines
    # ============================================================================

    baseline_pipe = None
    mask_pipe = None

    if not args.mask_only:
        print("\n" + "="*60)
        print("Loading BASELINE pipeline (no mask modulation)...")
        print("="*60)
        baseline_pipe = load_baseline_pipeline(
            torch_dtype=torch.bfloat16,
            device=args.device,
            base_model_path=args.base_model_path,
        )
        print("Baseline pipeline loaded successfully")

    if not args.baseline_only:
        print("\n" + "="*60)
        print("Loading MASK MODULATION pipeline...")
        print("="*60)
        mask_pipe = load_mask_modulation_pipeline(
            torch_dtype=torch.bfloat16,
            device=args.device,
            full_mask_model_path=args.full_mask_model_path,
        )
        print("Mask modulation pipeline loaded successfully")

    # ============================================================================
    # Generate videos for each sample
    # ============================================================================

    for idx, row in enumerate(samples):
        video_path = row['video']
        mask_path = row['input_mask']
        prompt = row['prompt']

        # Extract video ID from path for naming
        video_name = os.path.basename(video_path).replace('.mp4', '')
        print(f"\n{'='*60}")
        print(f"Processing {idx+1}/{len(samples)}: {video_name}")
        print(f"{'='*60}")
        print(f"Prompt: {prompt[:100]}...")
        print(f"Mask: {mask_path}")

        # ============================================================================
        # Generate baseline version
        # ============================================================================
        if baseline_pipe is not None:
            print("\n--- Generating BASELINE version (no mask) ---")
            try:
                baseline_video = baseline_pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    num_inference_steps=args.num_inference_steps,
                    cfg_scale=args.cfg_scale,
                    seed=args.seed + idx,
                    tiled=True,
                )

                baseline_output_path = os.path.join(
                    args.output_dir,
                    f"{video_name}_baseline_seed{args.seed + idx}.mp4"
                )
                save_video(baseline_video, baseline_output_path, fps=15, quality=5)
                print(f"Baseline video saved: {baseline_output_path}")

                # Free memory
                del baseline_video
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error generating baseline video: {e}")
                import traceback
                traceback.print_exc()

        # ============================================================================
        # Generate mask modulation version
        # ============================================================================
        if mask_pipe is not None:
            print("\n--- Generating MASK MODULATION version ---")
            try:
                # Load mask
                mask = load_mask(mask_path, args.height, args.width, args.num_frames)
                print(f"Mask loaded, shape: {mask.shape}")

                mask_video = mask_pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    input_mask=mask,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    num_inference_steps=args.num_inference_steps,
                    cfg_scale=args.cfg_scale,
                    seed=args.seed + idx,
                    tiled=True,
                )

                mask_output_path = os.path.join(
                    args.output_dir,
                    f"{video_name}_mask_seed{args.seed + idx}.mp4"
                )
                save_video(mask_video, mask_output_path, fps=15, quality=5)
                print(f"Mask modulation video saved: {mask_output_path}")

                # Free memory
                del mask_video
                del mask
                torch.cuda.empty_cache()

            except Exception as e:
                print(f"Error generating mask modulation video: {e}")
                import traceback
                traceback.print_exc()

    print("\n" + "="*60)
    print("Batch processing complete!")
    print(f"Output directory: {args.output_dir}")
    print("="*60)
