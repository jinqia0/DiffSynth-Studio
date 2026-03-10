import torch
import os
import pickle
from tqdm import tqdm
from .wan_video import WanVideoPipeline, ModelConfig
from ..models.wan_video_dit_mask_dualflow import WanMaskModelDualFlow


class WanVideoPipelineDualFlow(WanVideoPipeline):
    """Pipeline for WanMaskModelDualFlow that generates both video and mask.

    This pipeline extends WanVideoPipeline to handle the dual-output architecture
    of WanMaskModelDualFlow, which generates both video and mask from text prompts.

    The model has two branches:
    - Video branch: Generates video latents from noise
    - Mask branch: Generates mask latents from noise

    Returns:
        Tuple of (video, mask) where:
        - video: Generated video tensor (T, 3, H, W) in range [-1, 1]
        - mask: Generated mask tensor (T, 3, H, W) in range [-1, 1] (3-channel RGB format, same as video)
    """

    def __init__(self, device=None, torch_dtype=torch.bfloat16):
        if device is None:
            from ..core.device_utils import get_device_type
            device = get_device_type()
        super().__init__(device=device, torch_dtype=torch_dtype)

    def _denoise_dualflow(
        self,
        video_latents,
        mask_latents,
        context,
        clip_feature,
        y,
        timestep_list,
        cfg_scale,
        cfg_merge,
        switch_DiT_boundary,
        vace_reference_image,
        animate_pose_video,
        animate_face_video,
        use_gradient_checkpointing,
        use_gradient_checkpointing_offload,
        first_frame_latents,
        progress_bar_cmd=tqdm,
        base_intermediate_dir="intermediate_results",
        experiment_name="",
        skip_steps=0,
    ):
        """Denoising loop for dual-flow model.

        Simultaneously denoises video and mask latents through separate branches.
        Saves intermediate results if experiment_name is not empty.

        Args:
            skip_steps: Number of initial timesteps to skip. Default 0 (no skip).
                       Used when mask_latent_cond is provided with sigma-based interpolation
                       to match the noise level.
        """
        self.load_models_to_device(self.in_iteration_models)
        models = {name: getattr(self, name) for name in self.in_iteration_models}

        # Initialize save directory if specified
        if experiment_name:
            save_dir = os.path.join(base_intermediate_dir, experiment_name, "saved_data")
            viz_dir = os.path.join(base_intermediate_dir, experiment_name, "visualization")
            os.makedirs(save_dir, exist_ok=True)
            os.makedirs(viz_dir, exist_ok=True)
            print(f"Inference intermediate results will be saved to: {save_dir}")
            print(f"Visualization output will be saved to: {viz_dir}")

        # Adjust timestep_list if skipping initial steps
        if skip_steps > 0 and len(timestep_list) > skip_steps:
            denoise_timestep_list = timestep_list[skip_steps:]
        else:
            denoise_timestep_list = timestep_list

        for progress_id, timestep in enumerate(progress_bar_cmd(denoise_timestep_list)):
            # Switch DiT if necessary
            if timestep.item() < switch_DiT_boundary * 1000 and self.dit2 is not None and not models["dit"] is self.dit2:
                self.load_models_to_device(self.in_iteration_models_2)
                models["dit"] = self.dit2
                models["vace"] = self.vace2

            # Timestep
            timestep = timestep.unsqueeze(0).to(dtype=self.torch_dtype, device=self.device)

            # Model forward - get both video and mask predictions
            if isinstance(self.dit, WanMaskModelDualFlow):
                video_pred_posi, mask_pred_posi = self.dit(
                    x=video_latents,
                    mask_latents=mask_latents,
                    timestep=timestep,
                    context=context,
                    clip_feature=clip_feature,
                    y=y,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                )
            else:
                # Fallback to standard model
                video_pred_posi = self.model_fn(
                    latents=video_latents,
                    timestep=timestep,
                    context=context,
                    clip_feature=clip_feature,
                    y=y,
                    use_gradient_checkpointing=use_gradient_checkpointing,
                    use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                    **models,
                )
                mask_pred_posi = None

            # CFG handling
            if cfg_scale != 1.0:
                if cfg_merge:
                    video_pred_posi, video_pred_nega = video_pred_posi.chunk(2, dim=0)
                else:
                    # Compute negative prediction for mask too
                    if isinstance(self.dit, WanMaskModelDualFlow):
                        video_pred_nega, mask_pred_nega = self.dit(
                            x=video_latents,
                            mask_latents=mask_latents,
                            timestep=timestep,
                            context=context,
                            clip_feature=clip_feature,
                            y=y,
                            use_gradient_checkpointing=use_gradient_checkpointing,
                            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                        )
                    else:
                        video_pred_nega = self.model_fn(
                            latents=video_latents,
                            timestep=timestep,
                            context=context,
                            clip_feature=clip_feature,
                            y=y,
                            use_gradient_checkpointing=use_gradient_checkpointing,
                            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
                            **models,
                        )
                        mask_pred_nega = None

                video_pred = video_pred_nega + cfg_scale * (video_pred_posi - video_pred_nega)
                if mask_pred_nega is not None and mask_pred_posi is not None:
                    mask_pred = mask_pred_nega + cfg_scale * (mask_pred_posi - mask_pred_nega)
                elif mask_pred_posi is not None:
                    mask_pred = mask_pred_posi
            else:
                video_pred = video_pred_posi
                mask_pred = mask_pred_posi

            # Save intermediate results before stepping
            if experiment_name and mask_pred is not None:
                # Compute predicted clean latent at timestep 0 (mask_latent_final)
                # In flow matching: model predicts flow = noise - clean
                # To recover clean: clean = noisy - sigma * flow
                timestep_id_cpu = torch.argmin((self.scheduler.timesteps.cpu() - timestep.cpu()).abs())
                sigma = self.scheduler.sigmas[timestep_id_cpu].to(dtype=self.torch_dtype, device=self.device)
                mask_latent_final = mask_latents - sigma * mask_pred

                data = {
                    "step": progress_id,
                    "timestep": timestep.detach().cpu(),
                    "mask_pred": mask_pred.detach().cpu(),
                    "mask_latents": mask_latents.detach().cpu(),
                    "mask_latent_final": mask_latent_final.detach().cpu(),
                }
                save_path = os.path.join(save_dir, f"inference_step_{progress_id:04d}_timestep_{timestep.item():.1f}.pkl")
                with open(save_path, "wb") as f:
                    pickle.dump(data, f)

            # Scheduler step for video latents
            video_latents = self.scheduler.step(video_pred, denoise_timestep_list[progress_id], video_latents)
            if first_frame_latents is not None:
                video_latents[:, :, 0:1] = first_frame_latents

            # Scheduler step for mask latents
            if mask_pred is not None:
                mask_latents = self.scheduler.step(mask_pred, denoise_timestep_list[progress_id], mask_latents)

        # VACE (TODO: remove it)
        if vace_reference_image is not None or (animate_pose_video is not None and animate_face_video is not None):
            if vace_reference_image is not None and isinstance(vace_reference_image, list):
                f = len(vace_reference_image)
            else:
                f = 1
            video_latents = video_latents[:, :, f:]
            if mask_pred is not None:
                mask_latents = mask_latents[:, :, f:]

        return video_latents, mask_latents

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        negative_prompt: str = "",
        num_inference_steps=50,
        height=480,
        width=832,
        num_frames=81,
        seed=0,
        cfg_scale=5.0,
        output_type="floatpoint",
        tiled=True,
        tile_size=(30, 52),
        tile_stride=(15, 26),
        progress_bar_cmd=tqdm,
        vace_reference_image=None,
        vace_scale=1.0,
        vace_reference_video=None,
        animate_control_image=None,
        animate_pose_video=None,
        animate_face_video=None,
        animate_control_weight=1.0,
        animate_control_image_mode="reference",
        first_frame=None,
        first_frame_weight=0.8,
        first_frame_end_step=10,
        vap_hidden_state=None,
        vap_clip_feature=None,
        vap_prompt=" ",
        negative_vap_prompt=" ",
        tea_cache_steps=5,
        tea_cache_l1_thresh=None,
        tea_cache_model_id="",
        tea_cache_threshold=0.2,
        control_camera_latents=None,
        fuse_vae_embedding_in_latents=False,
        switch_DiT_boundary=0.0,
        use_gradient_checkpointing=False,
        use_gradient_checkpointing_offload=False,
        use_unified_sequence_parallel=False,
        motion_bucket_id=None,
        pos_prompt_weight=1.0,
        sigma_shift=5.0,
        sliding_window_size=None,
        sliding_window_stride=None,
        mask_latent_scale=None,
        mask_latent_cond=None,
        mask_latent_cond_scale=1.0,
        mask_denoising_start_step=None,
        base_intermediate_dir="intermediate_results",
        experiment_name="",
        **kwargs
    ):
        """Generate video and mask using dual-flow architecture.

        Args:
            prompt: Text prompt for generation
            negative_prompt: Negative prompt
            num_inference_steps: Number of denoising steps
            height: Video height
            width: Video width
            num_frames: Number of frames
            seed: Random seed
            cfg_scale: Classifier-free guidance scale
            output_type: "floatpoint" or "quantized"
            tiled: Whether to use tiled VAE decoding
            tile_size: Tile size for tiled processing (time, height, width)
            tile_stride: Tile stride for tiled processing
            progress_bar_cmd: Progress bar function
            mask_latent_scale: Scale factor for mask latents before VAE decoding.
                               If None or 1.0, no scaling is applied.
            mask_latent_cond: Optional pre-encoded mask latents to use as initial input.
                               If provided, noise will be added to these latents instead
                               of using pure random noise. Shape should be (B, C, T, H, W).
            mask_latent_cond_scale: Scale factor for mask_latent_cond before adding noise.
                                    Default is 1.0 (no scaling). Use e.g., 0.1 to reduce
                                    the conditioning signal strength.
            mask_denoising_start_step: Timestep index to start mask denoising from.
                                       If None (default) and mask_latent_cond is provided,
                                       defaults to 1 (skip first timestep). If mask_latent_cond
                                       is None, defaults to 0 (start from beginning).
                                       This parameter controls how many initial timesteps to skip
                                       in the denoising loop for mask latents.
            base_intermediate_dir: Base directory for saving intermediate results.
            experiment_name: Experiment name (subfolder under base_intermediate_dir).
                             If empty, intermediate results will not be saved.

        Returns:
            Tuple of (video, mask):
                - video: (T, 3, H, W) tensor in range [-1, 1]
                - mask: (T, 3, H, W) tensor in range [-1, 1] (3-channel RGB format)
        """
        # Scheduler
        self.scheduler.set_timesteps(num_inference_steps, denoising_strength=1.0, shift=sigma_shift)

        # Determine mask denoising start step
        if mask_denoising_start_step is None:
            mask_denoising_start_step = 1 if mask_latent_cond is not None else 0
        elif mask_denoising_start_step < 0:
            raise ValueError(f"mask_denoising_start_step must be >= 0, got {mask_denoising_start_step}")
        elif mask_denoising_start_step >= num_inference_steps:
            raise ValueError(f"mask_denoising_start_step ({mask_denoising_start_step}) must be < num_inference_steps ({num_inference_steps})")

        # Inputs - match original Pipeline structure but without input_mask
        inputs_posi = {
            "prompt": prompt,
            "vap_prompt": vap_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        inputs_nega = {
            "negative_prompt": negative_prompt,
            "negative_vap_prompt": negative_vap_prompt,
            "tea_cache_l1_thresh": tea_cache_l1_thresh,
            "tea_cache_model_id": tea_cache_model_id,
            "num_inference_steps": num_inference_steps,
        }
        cfg_merge = False
        inputs_shared = {
            "input_mask": None,  # Not used in dual flow
            "input_image": None,
            "end_image": None,
            "input_video": None,
            "denoising_strength": 1.0,
            "control_video": None,
            "reference_image": None,
            "camera_control_direction": None,
            "camera_control_speed": None,
            "camera_control_origin": None,
            "vace_video": None,
            "vace_video_mask": None,
            "vace_reference_image": vace_reference_image,
            "vace_scale": vace_scale,
            "seed": seed,
            "rand_device": "cpu",
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "cfg_scale": cfg_scale,
            "cfg_merge": cfg_merge,
            "sigma_shift": sigma_shift,
            "motion_bucket_id": motion_bucket_id,
            "longcat_video": None,
            "tiled": tiled,
            "tile_size": tile_size,
            "tile_stride": tile_stride,
            "sliding_window_size": sliding_window_size,
            "sliding_window_stride": sliding_window_stride,
            "input_audio": None,
            "audio_sample_rate": None,
            "s2v_pose_video": None,
            "audio_embeds": None,
            "s2v_pose_latents": None,
            "motion_video": None,
            "animate_pose_video": animate_pose_video,
            "animate_face_video": animate_face_video,
            "animate_inpaint_video": None,
            "animate_mask_video": None,
            "vap_video": None,
        }

        # Preprocess inputs using pipeline units
        for unit in self.units:
            inputs_shared, inputs_posi, inputs_nega = self.unit_runner(
                unit, self, inputs_shared, inputs_posi, inputs_nega
            )

        # Extract key inputs from inputs_shared
        video_latents = inputs_shared["latents"]
        clip_feature = inputs_shared.get("clip_feature")
        y = inputs_shared.get("y")
        first_frame_latents = inputs_shared.get("first_frame_latents")

        # Extract context from inputs_posi (not inputs_shared, since PromptEmbedder sets it there)
        context = inputs_posi["context"]

        # Initialize mask latents with random noise (same shape as video latents)
        length = video_latents.shape[2]
        shape = video_latents.shape
        torch.manual_seed(seed)

        if mask_latent_cond is not None:
            # Use provided mask latents as conditioning, add noise
            # Resize or crop to match video_latents shape if needed
            if mask_latent_cond.shape != video_latents.shape:
                print("Warning! mask_latent_cond.shape != video_latents.shape")
                # Simple resize by interpolation if needed
                import torch.nn.functional as F
                mask_latent_cond = F.interpolate(
                    mask_latent_cond,
                    size=video_latents.shape[2:],  # (T, H, W)
                    mode='trilinear' if len(mask_latent_cond.shape) == 5 else 'bilinear',
                    align_corners=False
                )

            # Apply scale factor to conditioning latents before adding noise
            if mask_latent_cond_scale != 1.0:
                mask_latent_cond = mask_latent_cond * mask_latent_cond_scale
                print(f"Applied mask_latent_cond scale factor: {mask_latent_cond_scale}")

            # Add noise to the conditioning latents
            noise = torch.randn(shape, device=self.device, dtype=self.torch_dtype)
            # In flow matching: noisy = clean + sigma * noise
            # Use sigma from the specified start timestep for interpolation
            sigma = self.scheduler.sigmas[mask_denoising_start_step].to(dtype=self.torch_dtype, device=self.device)
            mask_latents = (1 - sigma) * mask_latent_cond + sigma * noise

            print(f"Using mask latent conditioning: added noise with sigma={sigma:.4f} (timestep index {mask_denoising_start_step})")
            print(f"Mask denoising will start from timestep index {mask_denoising_start_step}")
        else:
            # Initialize with pure random noise
            mask_latents = torch.randn(shape, device=self.device, dtype=self.torch_dtype)

        # Denoise with dual flow (timesteps already set above)
        video_latents, mask_latents = self._denoise_dualflow(
            video_latents=video_latents,
            mask_latents=mask_latents,
            context=context,
            clip_feature=clip_feature,
            y=y,
            timestep_list=self.scheduler.timesteps,
            cfg_scale=cfg_scale,
            cfg_merge=False,
            switch_DiT_boundary=switch_DiT_boundary,
            vace_reference_image=vace_reference_image,
            animate_pose_video=animate_pose_video,
            animate_face_video=animate_face_video,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            first_frame_latents=first_frame_latents,
            progress_bar_cmd=progress_bar_cmd,
            base_intermediate_dir=base_intermediate_dir,
            experiment_name=experiment_name,
            skip_steps=mask_denoising_start_step,
        )

        # Post-processing
        for unit in self.post_units:
            inputs_shared["latents"] = video_latents
            inputs_shared, _, _ = self.unit_runner(unit, self, inputs_shared, inputs_posi, inputs_nega)

        # Decode video
        self.load_models_to_device(['vae'])
        video = self.vae.decode(video_latents, device=self.device, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

        # Decode mask
        # Mask latents are in same format as video latents, decode similarly

        # Apply scale factor to mask latents before VAE decoding if specified
        if mask_latent_scale is not None and mask_latent_scale != 1.0:
            mask_latents = mask_latents * mask_latent_scale

        mask = self.vae.decode(
            mask_latents,
            device=self.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride
        )
        # Keep mask in 3-channel format (same as video): (B, 3, T, H, W)

        # Convert output type
        if output_type == "quantized":
            video = self.vae_output_to_video(video)
            # Mask quantization: squeeze batch dimension, keep channels
            mask = mask.squeeze(0)  # (B, 3, T, H, W) -> (3, T, H, W)
        elif output_type == "floatpoint":
            video = video.squeeze(0)  # (B, 3, T, H, W) -> (3, T, H, W)
            mask = mask.squeeze(0)  # (B, 3, T, H, W) -> (3, T, H, W)

        self.load_models_to_device([])

        return video, mask

    @staticmethod
    def from_pretrained(
        torch_dtype=torch.bfloat16,
        device=None,
        model_configs=[],
        tokenizer_config=None,
        audio_processor_config=None,
        redirect_common_files=True,
        use_usp=False,
        vram_limit=None,
    ):
        """Load WanVideoPipelineDualFlow from pretrained models.

        Args:
            torch_dtype: PyTorch data type
            device: Device to load models on
            model_configs: List of ModelConfig for loading models
            tokenizer_config: Configuration for text tokenizer
            audio_processor_config: Configuration for audio processor
            redirect_common_files: Whether to redirect to safetensors
            use_usp: Whether to use unified sequence parallel
            vram_limit: VRAM limit in GB

        Returns:
            WanVideoPipelineDualFlow instance
        """
        if device is None:
            from ..core.device_utils import get_device_type
            device = get_device_type()

        if tokenizer_config is None:
            tokenizer_config = ModelConfig(
                model_id="Wan-AI/Wan2.1-T2V-1.3B",
                origin_file_pattern="google/umt5-xxl/"
            )

        # Call parent from_pretrained
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device=device,
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            audio_processor_config=audio_processor_config,
            redirect_common_files=redirect_common_files,
            use_usp=use_usp,
            vram_limit=vram_limit,
        )

        # Create DualFlow instance and transfer attributes
        dualflow_pipe = WanVideoPipelineDualFlow(
            device=device,
            torch_dtype=torch_dtype
        )
        dualflow_pipe.scheduler = pipe.scheduler
        dualflow_pipe.tokenizer = pipe.tokenizer
        dualflow_pipe.audio_processor = pipe.audio_processor
        dualflow_pipe.text_encoder = pipe.text_encoder
        dualflow_pipe.image_encoder = pipe.image_encoder
        dualflow_pipe.dit = pipe.dit
        dualflow_pipe.dit2 = pipe.dit2
        dualflow_pipe.vae = pipe.vae
        dualflow_pipe.motion_controller = pipe.motion_controller
        dualflow_pipe.vace = pipe.vace
        dualflow_pipe.vace2 = pipe.vace2
        dualflow_pipe.vap = pipe.vap
        dualflow_pipe.animate_adapter = pipe.animate_adapter
        dualflow_pipe.audio_encoder = pipe.audio_encoder
        dualflow_pipe.units = pipe.units
        dualflow_pipe.post_units = pipe.post_units
        dualflow_pipe.unit_runner = pipe.unit_runner
        dualflow_pipe.cfg_guided_model_fn = pipe.cfg_guided_model_fn
        dualflow_pipe.model_fn = pipe.model_fn
        dualflow_pipe.in_iteration_models = pipe.in_iteration_models
        dualflow_pipe.in_iteration_models_2 = pipe.in_iteration_models_2

        return dualflow_pipe
