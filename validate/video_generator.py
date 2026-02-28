import torch
import argparse
import os
import random
from diffsynth import save_video
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig


def generate_video(args):
    """生成视频，根据Lora路径是否存在决定是否使用Lora"""
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=[
            ModelConfig(path=args.dit_model_path, offload_device="cpu"),
            ModelConfig(path=args.text_encoder_path, offload_device="cpu"),
            ModelConfig(path=args.vae_path, offload_device="cpu"),
        ],
    )
    pipe.enable_vram_management()
    
    # 根据Lora路径是否存在决定是否使用Lora
    if args.lora_path and os.path.exists(args.lora_path):
        print("检测到Lora路径，加载Lora模型...")
        pipe.load_lora(pipe.dit, args.lora_path, alpha=args.lora_alpha)
        lora_used = True
    else:
        print("未检测到Lora路径，不使用Lora模型...")
        lora_used = False
    
    # 处理多个prompt
    gpu_id = args.device.split(":")[-1]
    prompts = args.prompts if isinstance(args.prompts, list) else [args.prompts]
    
    for i, prompt in enumerate(prompts):
        # 生成多个视频
        for j in range(args.num_videos_per_prompt):
            # 生成随机种子
            seed = random.randint(0, 2**31 - 1) if args.random_seed else (args.seed + j)
            
            print(f"正在生成视频 ({'Lora' if lora_used else 'No Lora'}) - Prompt {i+1}/{len(prompts)} (视频 {j+1}/{args.num_videos_per_prompt}): {prompt[:50]}...")
            
            video = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                seed=seed,
                tiled=args.tiled,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
            )
            
            output_filename = f"gpu_{gpu_id}_prompt_{i+1}_video_{j}.mp4"
            
            # 将视频保存到适当的子目录
            if lora_used:
                output_dir = os.path.join(args.output_dir, "with_lora")
            else:
                output_dir = os.path.join(args.output_dir, "no_lora")
            
            os.makedirs(output_dir, exist_ok=True)
            
            output_filepath = os.path.join(output_dir, output_filename)
            
            save_video(video, output_filepath, fps=args.fps, quality=args.quality)
            print(f"视频已保存: {output_filepath}")


def parse_prompts_from_file(file_path):
    """从文件中读取prompt，每行一个prompt"""
    with open(file_path, 'r', encoding='utf-8') as f:
        prompts = [line.strip() for line in f.readlines() if line.strip()]
    return prompts


def main():
    parser = argparse.ArgumentParser(description='视频生成脚本')
    parser.add_argument('--prompt_file', type=str, required=True, help='提示词文件路径，每行一个提示词')
    parser.add_argument('--lora_path', type=str, default='', help='Lora模型路径，如果路径存在则使用Lora')
    parser.add_argument('--lora_alpha', type=float, default=1.0, help='Lora权重')
    parser.add_argument('--output_dir', type=str, default='vbench/results', help='输出目录')
    parser.add_argument('--seed', type=int, default=0, help='随机种子')
    parser.add_argument('--random_seed', action='store_true', help='使用随机种子')
    parser.add_argument('--device', type=str, default='cuda', help='使用的设备')
    parser.add_argument('--dit_model_path', type=str, default='/home/hadoop-mtaigc-live/mhi/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/diffusion_pytorch_model.safetensors', help='DIT模型路径')
    parser.add_argument('--text_encoder_path', type=str, default='/home/hadoop-mtaigc-live/mhi/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth', help='文本编码器路径')
    parser.add_argument('--vae_path', type=str, default='/home/hadoop-mtaigc-live/mhi/checkpoints/Wan-AI/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth', help='VAE路径')
    parser.add_argument('--negative_prompt', type=str, default='Bright colors, overexposed, static, blurry details, subtitles, style, artwork, image, still, overall gray, worst quality, low quality, JPEG compression artifacts, ugly, deformed, extra fingers, poorly drawn hands, poorly drawn face, malformed limbs, fused fingers, still frame, messy background, three legs, crowded background people, walking backwards', help='负向提示')
    parser.add_argument('--num_frames', type=int, default=81, help='视频帧数')
    parser.add_argument('--fps', type=int, default=15, help='视频帧率')
    parser.add_argument('--quality', type=int, default=5, help='视频质量')
    parser.add_argument('--tiled', action='store_true', default=True, help='是否使用平铺生成')
    parser.add_argument('--num_videos_per_prompt', type=int, default=1, help='每个提示词生成的视频数量')
    parser.add_argument('--height', type=int, default=480, help='视频高度')
    parser.add_argument('--width', type=int, default=832, help='视频宽度')

    
    args = parser.parse_args()
    
    # 从文件读取prompts
    args.prompts = parse_prompts_from_file(args.prompt_file)
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    generate_video(args)


if __name__ == "__main__":
    main()