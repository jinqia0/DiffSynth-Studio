import torch
import os
import argparse
import traceback
from tqdm import tqdm
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.utils.data import save_video
from diffsynth.core.loader.file import load_state_dict
from peft import LoraConfig, inject_adapter_in_model


# Default negative prompt
DEFAULT_NEGATIVE_PROMPT = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸变的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

# Default LoRA target modules for Wan2.1-T2V-1.3B
# Matches training config: --lora_target_modules "q,k,v,o,ffn.0,ffn.2"
DEFAULT_LORA_TARGET_MODULES = ["q", "k", "v", "o", "ffn.0", "ffn.2"]


def load_prompts_from_file(prompts_path, max_prompts=None):
    """
    Load prompts from text file.
    Each line is a prompt, and the line number (1-indexed) is used for naming.

    Args:
        prompts_path: Path to the prompts text file
        max_prompts: Maximum number of prompts to load (None = load all)

    Returns:
        prompts: List of (line_number, prompt) tuples
    """
    prompts = []

    if not os.path.exists(prompts_path):
        print(f"Warning: Prompts file {prompts_path} not found. Using default prompts.")
        return get_default_prompts()

    try:
        with open(prompts_path, 'r', encoding='utf-8') as f:
            for line_number, line in enumerate(f, start=1):
                # Stop if we've reached max_prompts
                if max_prompts is not None and len(prompts) >= max_prompts:
                    break

                prompt = line.strip()
                # Skip empty lines and lines starting with #
                if prompt and not prompt.startswith('#'):
                    prompts.append((line_number, prompt))

        if max_prompts is not None:
            print(f"Loaded {len(prompts)} prompts from {prompts_path} (max: {max_prompts})")
        else:
            print(f"Loaded {len(prompts)} prompts from {prompts_path}")
        return prompts

    except Exception as e:
        print(f"Error loading prompts file: {e}. Using default prompts.")
        return get_default_prompts()


def get_default_prompts():
    """Return default prompts for testing."""
    return [
        (1, '纪实摄影风格画面，一只活泼的小狗在绿茵茵的草地上迅速奔跑。小狗毛色棕黄，两只耳朵立起，神情专注而欢快。阳光洒在它身上，使得毛发看上去格外柔软而闪亮。背景是一片开阔的草地，偶尔点缀着几朵野花，远处隐约可见蓝天和几片白云。'),
        (2, '一名宇航员身穿太空服，面朝镜头骑着一匹机械马在火星表面驰骋。红色的荒凉地表延伸至远方，点缀着巨大的陨石坑和奇特的岩石结构。机械马的步伐稳健，扬起微弱的尘埃，展现出未来科技与原始探索的完美结合。'),
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Single-GPU Batch Inference for Wan2.1-T2V"
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="GPU ID (0-indexed). CUDA_VISIBLE_DEVICES should be set in shell script."
    )
    parser.add_argument(
        "--start_line",
        type=int,
        required=True,
        help="Starting line number (1-indexed) from prompts.txt"
    )
    parser.add_argument(
        "--end_line",
        type=int,
        required=True,
        help="Ending line number (1-indexed, inclusive) from prompts.txt"
    )
    parser.add_argument(
        "--prompts_path",
        type=str,
        default="prompts.txt",
        help="Path to text file with prompts (one per line). Default: prompts.txt"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="output_multi_gpu",
        help="Output directory for generated videos"
    )
    parser.add_argument(
        "--model_id",
        type=str,
        default="Wan-AI/Wan2.1-T2V-1.3B",
        help="HuggingFace model ID (used if --model_path is not specified)"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to local model directory (overrides --model_id). "
             "Directory should contain: diffusion_pytorch_model.safetensors, "
             "models_t5_umt5-xxl-enc-bf16.pth, Wan2.1_VAE.pth, and google/umt5-xxl/"
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        default=None,
        help="Path to LoRA checkpoint file (.safetensors or .pth)"
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank (must match training config). Default: 32"
    )
    parser.add_argument(
        "--lora_target_modules",
        type=str,
        nargs='+',
        default=DEFAULT_LORA_TARGET_MODULES,
        help="List of LoRA target modules. "
             "Default: q k v o ffn.0 ffn.2 (matches training config)"
    )
    parser.add_argument(
        "--lora_scale",
        type=float,
        default=1.0,
        help="LoRA scale factor for adjusting LoRA strength. Default: 1.0"
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=DEFAULT_NEGATIVE_PROMPT,
        help="Negative prompt for all generations"
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Video height"
    )
    parser.add_argument(
        "--width",
        type=int,
        default=832,
        help="Video width"
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help="Number of frames"
    )
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of inference steps"
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale"
    )
    parser.add_argument(
        "--global_seed",
        type=int,
        default=42,
        help="Global random seed"
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=15,
        help="Output video FPS"
    )
    parser.add_argument(
        "--quality",
        type=int,
        default=5,
        help="Video encoding quality (1-10, higher is better)"
    )
    parser.add_argument(
        "--tiled",
        action='store_true',
        default=True,
        help="Use tiled VAE encoding/decoding for lower VRAM"
    )
    parser.add_argument(
        "--no_tiled",
        action='store_true',
        help="Disable tiled VAE encoding/decoding"
    )
    parser.add_argument(
        "--tile_height",
        type=int,
        default=30,
        help="Tile height for tiled VAE"
    )
    parser.add_argument(
        "--tile_width",
        type=int,
        default=52,
        help="Tile width for tiled VAE"
    )
    parser.add_argument(
        "--verbose",
        action='store_true',
        help="Print verbose output"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Handle tiled argument
    if args.no_tiled:
        args.tiled = False

    # Get actual GPU from environment (set by shell script)
    cuda_device = os.environ.get('CUDA_VISIBLE_DEVICES', '0')
    device = f"cuda:{cuda_device}"

    # Validate local model path if provided
    if args.model_path:
        if not os.path.exists(args.model_path):
            print(f"Error: Model path does not exist: {args.model_path}")
            return

        # Check for required model files
        required_files = [
            "diffusion_pytorch_model.safetensors",
            "models_t5_umt5-xxl-enc-bf16.pth",
            "Wan2.1_VAE.pth",
            "google/umt5-xxl/",
        ]

        missing_files = []
        for f in required_files:
            full_path = os.path.join(args.model_path, f)
            if not os.path.exists(full_path):
                missing_files.append(f)

        if missing_files:
            print(f"Warning: The following required files/dirs are missing in model path:")
            for f in missing_files:
                print(f"  - {f}")
            print("Proceeding anyway, but loading may fail...")

    # Validate LoRA path if provided
    if args.lora_path:
        if not os.path.exists(args.lora_path):
            print(f"Error: LoRA checkpoint does not exist: {args.lora_path}")
            return

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine model source for display
    model_source = args.model_path if args.model_path else args.model_id
    model_type = "Local" if args.model_path else "HuggingFace"

    print(f"{'='*60}")
    print(f"Single-GPU Inference for Wan2.1-T2V")
    print(f"{'='*60}")
    print(f"GPU: cuda:{cuda_device} (CUDA_VISIBLE_DEVICES={cuda_device})")
    print(f"Model ({model_type}): {model_source}")
    if args.lora_path:
        print(f"LoRA: {args.lora_path} (rank={args.lora_rank}, scale={args.lora_scale})")
    print(f"Output directory: {args.output_dir}")
    print(f"Line range: {args.start_line}-{args.end_line}")
    print(f"{'='*60}")

    # Load all prompts first
    if args.prompts_path:
        all_prompts = load_prompts_from_file(args.prompts_path, None)  # Load all
    else:
        all_prompts = get_default_prompts()

    # Filter to assigned line range
    prompts = [
        (line_number, prompt) for line_number, prompt in all_prompts
        if args.start_line <= line_number <= args.end_line
    ]

    if len(prompts) == 0:
        print(f"Error: No prompts in line range {args.start_line}-{args.end_line}!")
        return

    print(f"Processing {len(prompts)} prompts (lines {prompts[0][0]}-{prompts[-1][0]})")

    # Load pipeline
    print(f"\n{'='*60}")
    print("Loading WanVideoPipeline...")
    print(f"{'='*60}")

    # Build model configs based on whether using local path or remote model_id
    if args.model_path:
        # Use local model paths
        model_base = args.model_path
        model_configs = [
            ModelConfig(
                path=os.path.join(model_base, "diffusion_pytorch_model.safetensors"),
                skip_download=True
            ),
            ModelConfig(
                path=os.path.join(model_base, "models_t5_umt5-xxl-enc-bf16.pth"),
                skip_download=True
            ),
            ModelConfig(
                path=os.path.join(model_base, "Wan2.1_VAE.pth"),
                skip_download=True
            ),
        ]
        tokenizer_config = ModelConfig(
            path=os.path.join(model_base, "google/umt5-xxl/"),
            skip_download=True
        )
    else:
        # Use HuggingFace remote model
        model_configs = [
            ModelConfig(
                model_id=args.model_id,
                origin_file_pattern="diffusion_pytorch_model*.safetensors"
            ),
            ModelConfig(
                model_id=args.model_id,
                origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"
            ),
            ModelConfig(
                model_id=args.model_id,
                origin_file_pattern="Wan2.1_VAE.pth"
            ),
        ]
        tokenizer_config = ModelConfig(
            model_id=args.model_id,
            origin_file_pattern="google/umt5-xxl/"
        )

    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
    )

    # Load LoRA checkpoint if provided
    if args.lora_path is not None:
        print(f"\nLoading LoRA checkpoint from {args.lora_path}...")
        print(f"LoRA rank: {args.lora_rank}")
        print(f"LoRA target modules: {args.lora_target_modules}")

        try:
            # Inject LoRA adapters
            lora_config = LoraConfig(
                r=args.lora_rank,
                lora_alpha=args.lora_rank,
                target_modules=args.lora_target_modules,
            )
            pipe.dit = inject_adapter_in_model(lora_config, pipe.dit)

            print("LoRA adapters injected successfully")

            # Load LoRA weights
            lora_state_dict = load_state_dict(
                args.lora_path,
                torch_dtype=torch.bfloat16,
                device=device
            )
            load_result = pipe.dit.load_state_dict(lora_state_dict, strict=False)

            print(f"LoRA checkpoint loaded: {len(lora_state_dict)} keys")
            if len(load_result[1]) > 0:
                print(f"Warning: Unexpected keys (first 10): {load_result[1][:10]}")
            if len(load_result[0]) > 0:
                print(f"Missing keys (first 10): {load_result[0][:10]}")

            # Apply LoRA scale factor
            if args.lora_scale != 1.0:
                for name, param in pipe.dit.named_parameters():
                    if 'lora_' in name:
                        param.data *= args.lora_scale
                print(f"LoRA scale applied: {args.lora_scale}")

        except Exception as e:
            print(f"Error loading LoRA: {e}")
            traceback.print_exc()
            print("Proceeding without LoRA...")

    print(f"\n{'='*60}")
    print("Starting inference...")
    print(f"{'='*60}")

    # Process each sample
    success_count = 0
    error_count = 0

    with tqdm(total=len(prompts), desc="Processing") as pbar:
        for idx, (line_number, prompt) in enumerate(prompts):
            try:
                # Prepare output path: video_{gpu_id}_{line_number}.mp4
                output_filename = f"video_{args.gpu_id}_{line_number}.mp4"
                output_path = os.path.join(args.output_dir, output_filename)

                # Generate video
                video = pipe(
                    prompt=prompt,
                    negative_prompt=args.negative_prompt,
                    height=args.height,
                    width=args.width,
                    num_frames=args.num_frames,
                    num_inference_steps=args.num_inference_steps,
                    cfg_scale=args.cfg_scale,
                    seed=args.global_seed + line_number,
                    tiled=args.tiled,
                    tile_size=(args.tile_height, args.tile_width) if args.tiled else None,
                    tile_stride=(args.tile_height // 2, args.tile_width // 2) if args.tiled else None,
                )

                # Save video
                save_video(video, output_path, fps=args.fps, quality=args.quality)

                success_count += 1
                pbar.set_postfix({'success': success_count, 'error': error_count})

                if args.verbose:
                    print(f"[Line {line_number}] Saved to {output_path}")

                # Clean up
                del video
                torch.cuda.empty_cache()

            except Exception as e:
                error_count += 1
                pbar.set_postfix({'success': success_count, 'error': error_count})
                if args.verbose:
                    print(f"[Line {line_number}] ERROR: {e}")
                else:
                    print(f"[Line {line_number}] ERROR: {str(e)[:100]}")

    # Print summary
    print(f"\n{'='*60}")
    print("Processing Complete!")
    print(f"{'='*60}")
    print(f"Total processed: {len(prompts)}")
    print(f"Successful: {success_count}")
    print(f"Failed: {error_count}")
    print(f"Output directory: {args.output_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
