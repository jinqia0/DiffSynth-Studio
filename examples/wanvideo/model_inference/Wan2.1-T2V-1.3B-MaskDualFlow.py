import torch
import numpy as np
from PIL import Image
import csv
import argparse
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


def load_mask_from_npz(mask_path, num_frames=None, height=None, width=None):
    """Load mask frames from npz file and convert to tensor format.

    Args:
        mask_path: Path to .npz file containing mask frames
        num_frames: Number of frames to use (None to use all frames)
        height: Target height (None to use original height)
        width: Target width (None to use original width)

    Returns:
        mask_tensor: Tensor of shape (T, H, W) with values in [0, 1]
    """
    data = np.load(mask_path)

    # Get all frame keys sorted
    frame_keys = sorted([k for k in data.keys() if k.startswith('frame_')])

    if num_frames is None:
        num_frames = len(frame_keys)

    # Load frames
    frames = []
    for i in range(min(num_frames, len(frame_keys))):
        frame = data[frame_keys[i]]
        # Normalize to [0, 1] if not already
        if frame.max() > 1:
            frame = frame.astype(np.float32) / 255.0
        else:
            frame = frame.astype(np.float32)
        frames.append(frame)

    # Stack frames: (T, H, W)
    mask_tensor = np.stack(frames, axis=0)

    # Resize if needed
    if height is not None or width is not None:
        orig_h, orig_w = mask_tensor.shape[1], mask_tensor.shape[2]
        target_h = height if height is not None else orig_h
        target_w = width if width is not None else orig_w

        if orig_h != target_h or orig_w != target_w:
            from torchvision.transforms import functional as F
            mask_tensor = torch.from_numpy(mask_tensor).unsqueeze(1)  # (T, 1, H, W)
            mask_tensor = F.resize(mask_tensor, (target_h, target_w), antialias=True)
            mask_tensor = mask_tensor.squeeze(1).numpy()  # (T, H, W)

    return torch.from_numpy(mask_tensor).float()


def mask_to_latents(mask_tensor, pipe, tiled=True, tile_size=(30, 52), tile_stride=(15, 26)):
    """Convert mask tensor to latents using VAE encoder.

    Args:
        mask_tensor: Mask tensor of shape (T, H, W) with values in [0, 1]
        pipe: WanVideoPipelineDualFlow instance
        tiled: Whether to use tiled VAE encoding
        tile_size: Tile size for tiled processing
        tile_stride: Tile stride for tiled processing

    Returns:
        mask_latents: Mask latents of shape (B, C, T, H, W)
    """
    # Convert mask tensor to list of PIL Images
    mask_images = []
    for i in range(mask_tensor.shape[0]):
        frame = mask_tensor[i].cpu().numpy()
        # Convert to grayscale PIL Image
        img = Image.fromarray((frame * 255).astype(np.uint8), mode='L')
        # Convert to RGB by repeating the single channel
        img = img.convert('RGB')
        mask_images.append(img)

    # Load VAE to device
    pipe.load_models_to_device(['vae'])

    # Encode mask using VAE
    mask_video = pipe.preprocess_video(mask_images)
    mask_latents = pipe.vae.encode(
        mask_video,
        device=pipe.device,
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride
    ).to(dtype=pipe.torch_dtype, device=pipe.device)

    return mask_latents


def parse_args():
    parser = argparse.ArgumentParser(description="Wan2.1-T2V-1.3B-MaskDualFlow Inference with Mask Latent Conditioning")
    parser.add_argument("--checkpoint_path", type=str,
                        default="/home/hadoop-mtaigc-live/mhi/DiffSynth-Studio/models/train/Wan2.1-T2V-1.3B-MaskDualFlow_lora-latent-0.1/20260302_165928/step-3000.safetensors",
                        help="Path to LoRA checkpoint")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to use")
    parser.add_argument("--csv_path", type=str,
                        default="/mnt/dolphinfs/hdd_pool/docker/user/hadoop-mtaigc-live/jinqiao02/mhi/DiffSynth-Studio/data/dataset_mask/metadata.csv",
                        help="Path to CSV file with video, mask, and prompt columns")
    parser.add_argument("--csv_row", type=int, default=1, help="Row index in CSV (0-based, excluding header)")
    parser.add_argument("--use_mask_latent_cond", action="store_true",
                        help="Use existing mask latent as conditioning (with noise added)")
    parser.add_argument("--mask_latent_scale", type=float, default=10.0,
                        help="Scale factor for mask latents before VAE decoding (applied at output). "
                             "If None, no scaling is applied. Default: None")
    parser.add_argument("--mask_latent_cond_scale", type=float, default=0.1,
                        help="Scale factor for mask_latent_cond before adding noise (applied at input). "
                             "Use values like 0.1 to reduce conditioning strength. Default: 0.1")
    parser.add_argument("--mask_denoising_start_step", type=int, default=None,
                        help="Timestep index to start mask denoising from. If None (default) and "
                             "mask_latent_cond is provided, defaults to 1 (skip first timestep). "
                             "If mask_latent_cond is None, defaults to 0 (start from beginning). "
                             "This controls how many initial timesteps to skip in the denoising loop "
                             "for mask latents. Must be less than num_inference_steps.")
    parser.add_argument("--height", type=int, default=480, help="Video height")
    parser.add_argument("--width", type=int, default=832, help="Video width")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Number of inference steps")
    parser.add_argument("--cfg_scale", type=float, default=1.0, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--use_gradient_checkpointing", action="store_true", help="Use gradient checkpointing")
    parser.add_argument("--use_gradient_checkpointing_offload", action="store_true",
                        help="Use gradient checkpointing with CPU offload")
    parser.add_argument("--tiled", action="store_true", default=True, help="Use tiled VAE decoding")
    parser.add_argument("--output_prefix", type=str, default="test",
                        help="Prefix for output filenames")
    parser.add_argument("--experiment_name", type=str, default="",
                        help="Experiment name for saving intermediate results. "
                             "If empty, intermediate results will not be saved. "
                             "If set, results will be saved to {base_intermediate_dir}/{experiment_name}/")
    parser.add_argument("--base_intermediate_dir", type=str, default="intermediate_results",
                        help="Base directory for saving intermediate results")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # ============================================================================
    # Load pipeline
    # ============================================================================
    print(f"Loading pipeline with checkpoint: {args.checkpoint_path}")
    pipe = load_mask_dualflow_pipeline(
        torch_dtype=torch.bfloat16,
        device=args.device,
        checkpoint_path=args.checkpoint_path,
    )

    # ============================================================================
    # Load data from CSV
    # ============================================================================
    print(f"\nLoading data from CSV: {args.csv_path}, row: {args.csv_row}")
    with open(args.csv_path, 'r') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        if args.csv_row >= len(rows):
            raise ValueError(f"CSV row {args.csv_row} out of range (total rows: {len(rows)})")
        row = rows[args.csv_row]

    video_path = row['video']
    mask_path = row['input_mask']
    prompt = row['prompt']

    print(f"Video: {video_path}")
    print(f"Mask: {mask_path}")
    print(f"Prompt: {prompt}")

    # ============================================================================
    # Prepare mask latent conditioning (if enabled)
    # ============================================================================
    mask_latent_cond = None
    if args.use_mask_latent_cond:
        print(f"\nLoading mask from {mask_path}...")
        mask_tensor = load_mask_from_npz(
            mask_path,
            num_frames=args.num_frames,
            height=args.height,
            width=args.width
        )
        print(f"Mask tensor shape: {mask_tensor.shape}")

        print("Converting mask to latents...")
        mask_latent_cond = mask_to_latents(mask_tensor, pipe, tiled=args.tiled)
        print(f"Mask latent conditioning shape: {mask_latent_cond.shape}")
        print(f"Mask latent cond scale: {args.mask_latent_cond_scale} (will be applied in pipeline)")

    # ============================================================================
    # Inference
    # ============================================================================
    print("\nRunning inference...")
    print(f"Parameters:")
    print(f"  - cfg_scale: {args.cfg_scale}")
    print(f"  - num_inference_steps: {args.num_inference_steps}")
    print(f"  - seed: {args.seed}")
    print(f"  - mask_latent_cond: {'Enabled' if mask_latent_cond is not None else 'Disabled'}")
    print(f"  - mask_latent_cond_scale: {args.mask_latent_cond_scale}")
    print(f"  - mask_denoising_start_step: {args.mask_denoising_start_step if args.mask_denoising_start_step is not None else 'Auto'}")
    print(f"  - mask_latent_scale: {args.mask_latent_scale}")
    print(f"  - experiment_name: {args.experiment_name if args.experiment_name else 'None (intermediate results disabled)'}")

    negative_prompt = "overly saturated, overexposed, static, blurry details, subtitles, style, work, painting, frame, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, distorted, disfigured, misshapen limbs, fused fingers, static shot, cluttered background, three legs, many people in background, walking backwards"

    video, mask_output = pipe(
        prompt=prompt,
        negative_prompt=negative_prompt,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.num_inference_steps,
        cfg_scale=args.cfg_scale,
        seed=args.seed,
        tiled=args.tiled,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        mask_latent_cond=mask_latent_cond,
        mask_latent_cond_scale=args.mask_latent_cond_scale,
        mask_denoising_start_step=args.mask_denoising_start_step,
        mask_latent_scale=args.mask_latent_scale,
        base_intermediate_dir=args.base_intermediate_dir,
        experiment_name=args.experiment_name,
    )

    # ============================================================================
    # Save outputs
    # ============================================================================
    print("\nSaving outputs...")

    # Save video
    video_frames = video.float().permute(1, 2, 3, 0).cpu().numpy()  # (C,T,H,W) -> (T,H,W,C)
    video_frames = ((video_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
    video_output_path = f"{args.output_prefix}_video.mp4"
    save_video(video_frames, video_output_path, fps=15, quality=5)
    print(f"Video saved: {video_output_path}")

    # Save mask video
    print(f"mask_output shape: {mask_output.shape}, dtype: {mask_output.dtype}")
    mask_raw_path = f"{args.output_prefix}_mask_raw.npy"
    np.save(mask_raw_path, mask_output.cpu().float().numpy())
    print(f"Raw mask saved: {mask_raw_path}")

    # Note: mask_latent_scale is already applied in the pipeline before VAE decoding
    # So mask_output is already the scaled version if mask_latent_scale was set
    # mask is (3, T, H, W), permute to (T, H, W, 3) for video saving
    mask_frames = mask_output.permute(1, 2, 3, 0).float().cpu().numpy()
    mask_frames = ((mask_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
    mask_video_path = f"{args.output_prefix}_mask.mp4"
    save_video(mask_frames, mask_video_path, fps=15, quality=5)
    print(f"Mask video saved: {mask_video_path}")

    # Save first frame mask
    mask_first_frame = ((mask_output[:, 0, :, :].cpu().float().permute(1, 2, 0) + 1) * 127.5).clip(0, 255).numpy().astype(np.uint8)
    mask_first_frame_path = f"{args.output_prefix}_mask_first_frame.png"
    Image.fromarray(mask_first_frame).save(mask_first_frame_path)
    print(f"First frame mask saved: {mask_first_frame_path}")

    print("\nDone!")
