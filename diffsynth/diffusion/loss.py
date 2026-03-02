from .base_pipeline import BasePipeline
import torch
import pickle
import os


def FlowMatchSFTLossDualFlow(pipe: BasePipeline, **inputs):
    """Loss function for WanMaskModelDualFlow with separate video and mask outputs."""
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise_mask = torch.randn_like(inputs["mask_latents"])
    inputs["mask_latents"] = pipe.scheduler.add_noise(inputs["mask_latents"] * 0.1, noise_mask, timestep)
    training_target_mask = pipe.scheduler.training_target(inputs["mask_latents"], noise_mask, timestep)

    inputs["latents"] = None

    # === Model Forward Pass ===
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    _, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    # Diffusion loss on latents
    loss = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
    loss = loss * pipe.scheduler.training_weight(timestep)

    return loss


class FlowMatchSFTLossDualFlowWithSave:
    """Loss function for WanMaskModelDualFlow with data saving capability.

    Saves training intermediate results to a unified directory structure:
    intermediate_results/
        {experiment_name}/
            saved_data/      # pkl files
            visualization/   # visualization output

    Usage:
        # Configure before training:
        from diffsynth.diffusion.loss import FlowMatchSFTLossDualFlowWithSave
        FlowMatchSFTLossDualFlowWithSave.EXPERIMENT_NAME = "training_lora_2"
        FlowMatchSFTLossDualFlowWithSave.SAVE_INTERMEDIATE = True

        # Create loss function:
        loss_fn = FlowMatchSFTLossDualFlowWithSave(save_interval=1)
    """

    # Global configuration for unified directory structure
    # Base directory for all intermediate results
    BASE_INTERMEDIATE_DIR = "intermediate_results"
    # Experiment name (subfolder under BASE_INTERMEDIATE_DIR)
    # Examples: "training_lora_2", "inference_loss_0.1"
    EXPERIMENT_NAME = "training_lora_2"
    # Whether to save intermediate results (set to False to disable)
    SAVE_INTERMEDIATE = True

    def __init__(self, save_interval=1):
        """
        Args:
            save_interval: Save every N batches (to avoid excessive I/O)
        """
        self.save_interval = save_interval
        self.step_count = 0
        self.is_main_process = self._check_is_main_process()
        if self.is_main_process and self.SAVE_INTERMEDIATE:
            # Create unified directory structure
            self.save_dir = os.path.join(self.BASE_INTERMEDIATE_DIR, self.EXPERIMENT_NAME, "saved_data")
            self.viz_dir = os.path.join(self.BASE_INTERMEDIATE_DIR, self.EXPERIMENT_NAME, "visualization")
            os.makedirs(self.save_dir, exist_ok=True)
            os.makedirs(self.viz_dir, exist_ok=True)
            print(f"Training intermediate results will be saved to: {self.save_dir}")
            print(f"Visualization output will be saved to: {self.viz_dir}")
        else:
            self.save_dir = None
            self.viz_dir = None

    @staticmethod
    def _check_is_main_process():
        """Check if current process is the main process (rank 0)."""
        if torch.distributed.is_initialized():
            return torch.distributed.get_rank() == 0
        return True

    def __call__(self, pipe: BasePipeline, **inputs):
        """Compute loss and optionally save training data to pkl file."""
        return self.forward(pipe, **inputs)

    def forward(self, pipe: BasePipeline, **inputs):
        max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
        min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

        timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

        # Generate noise and save it
        noise_mask = torch.randn_like(inputs["mask_latents"])

        # Save original mask_latents before adding noise
        mask_latents_original = inputs["mask_latents"].clone()

        # Add noise to mask_latents
        inputs["mask_latents"] = pipe.scheduler.add_noise(inputs["mask_latents"], noise_mask, timestep)

        # Save noisy mask_latents
        mask_latents_noisy = inputs["mask_latents"].clone()

        # Compute training target
        training_target_mask = pipe.scheduler.training_target(inputs["mask_latents"], noise_mask, timestep)

        inputs["latents"] = None

        # === Model Forward Pass ===
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        _, mask_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

        # Diffusion loss on latents
        loss = torch.nn.functional.mse_loss(mask_pred.float(), training_target_mask.float())
        loss = loss * pipe.scheduler.training_weight(timestep)

        # Compute denoised mask_latent_pred from mask_pred
        # In flow matching: model predicts flow = noise - clean
        # To recover clean: clean = noisy - sigma * flow
        timestep_id_cpu = torch.argmin((pipe.scheduler.timesteps.cpu() - timestep.cpu()).abs())
        sigma = pipe.scheduler.sigmas[timestep_id_cpu].to(dtype=pipe.torch_dtype, device=pipe.device)
        mask_latent_pred = mask_latents_noisy - sigma * mask_pred

        # Save data to pkl file at specified intervals
        if self.step_count % self.save_interval == 0:
            self._save_data(
                step=self.step_count,
                noise_mask=noise_mask,
                mask_latents_original=mask_latents_original,
                mask_latents_noisy=mask_latents_noisy,
                training_target_mask=training_target_mask,
                mask_pred=mask_pred,
                mask_latent_pred=mask_latent_pred,
                timestep=timestep,
            )

        self.step_count += 1
        return loss

    def _save_data(self, step, noise_mask, mask_latents_original, mask_latents_noisy,
                   training_target_mask, mask_pred, mask_latent_pred, timestep):
        """Save training data to pkl file (only on main process)."""
        if not self.is_main_process:
            return

        # Convert tensors to CPU for saving
        data = {
            "step": step,
            "noise_mask": noise_mask.detach().cpu(),
            "mask_latents_original": mask_latents_original.detach().cpu(),
            "mask_latents_noisy": mask_latents_noisy.detach().cpu(),
            "training_target_mask": training_target_mask.detach().cpu(),
            "mask_pred": mask_pred.detach().cpu(),
            "mask_latent_pred": mask_latent_pred.detach().cpu(),
            "timestep": timestep.detach().cpu(),
        }

        save_path = os.path.join(self.save_dir, f"training_data_step_{timestep.item():.1f}.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(data, f)


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))

    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    
    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)
    
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    
    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False
    
    def initialize(self, device):
        import lpips # TODO: remove it
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory
    
    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]
            
            target = (latents_ - inputs_shared["latents"]) / (sigma_ - sigma)
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss
    
    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss
