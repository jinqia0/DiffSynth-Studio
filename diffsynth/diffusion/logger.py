import os, torch, json
from accelerate import Accelerator


class ModelLogger:
    def __init__(self, output_path, remove_prefix_in_ckpt=None, state_dict_converter=lambda x:x, log_interval=1):
        self.output_path = output_path
        self.remove_prefix_in_ckpt = remove_prefix_in_ckpt
        self.state_dict_converter = state_dict_converter
        self.num_steps = 0
        self.log_interval = log_interval
        self.losses = []  # Store loss history: [{"step": n, "loss": value}, ...]
        self.epoch_losses = []  # Store losses for current epoch


    def on_step_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None, **kwargs):
        self.num_steps += 1
        loss = kwargs.get("loss")

        # Record loss
        if loss is not None:
            loss_value = loss.detach().float().item() if torch.is_tensor(loss) else float(loss)
            self.epoch_losses.append(loss_value)

            # Log at specified interval
            if self.log_interval > 0 and self.num_steps % self.log_interval == 0:
                avg_loss = sum(self.epoch_losses[-self.log_interval:]) / min(len(self.epoch_losses), self.log_interval)
                self.losses.append({"step": self.num_steps, "loss": loss_value, "avg_loss": avg_loss})
                # self._print_loss_info(self.num_steps, loss_value, avg_loss)

        # Save model at specified steps
        if save_steps is not None and self.num_steps % save_steps == 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")


    def on_epoch_end(self, accelerator: Accelerator, model: torch.nn.Module, epoch_id):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            # Save model checkpoint
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, f"epoch-{epoch_id}.safetensors")
            accelerator.save(state_dict, path, safe_serialization=True)

            # Record epoch loss statistics
            if self.epoch_losses:
                epoch_avg = sum(self.epoch_losses) / len(self.epoch_losses)
                self.losses.append({"epoch": epoch_id, "epoch_avg_loss": epoch_avg, "epoch_steps": len(self.epoch_losses)})
                print(f"\n[Epoch {epoch_id}] Average Loss: {epoch_avg:.6f} (steps: {len(self.epoch_losses)})")

            # Save loss history to JSON
            self.save_loss_history()

        # Reset epoch losses
        self.epoch_losses = []


    def on_training_end(self, accelerator: Accelerator, model: torch.nn.Module, save_steps=None):
        if save_steps is not None and self.num_steps % save_steps != 0:
            self.save_model(accelerator, model, f"step-{self.num_steps}.safetensors")
        # Final save of loss history
        self.save_loss_history()


    def save_loss_history(self):
        """Save loss history to JSON file."""
        os.makedirs(self.output_path, exist_ok=True)
        loss_path = os.path.join(self.output_path, "loss_history.json")
        with open(loss_path, "w") as f:
            json.dump(self.losses, f, indent=2)


    def _print_loss_info(self, step, loss, avg_loss):
        """Print loss information to console."""
        print(f"Step {step}: loss={loss:.6f}, avg={avg_loss:.6f}")


    def save_model(self, accelerator: Accelerator, model: torch.nn.Module, file_name):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            state_dict = accelerator.get_state_dict(model)
            state_dict = accelerator.unwrap_model(model).export_trainable_state_dict(state_dict, remove_prefix=self.remove_prefix_in_ckpt)
            state_dict = self.state_dict_converter(state_dict)
            os.makedirs(self.output_path, exist_ok=True)
            path = os.path.join(self.output_path, file_name)
            accelerator.save(state_dict, path, safe_serialization=True)
            # Save loss history when model is saved
            self.save_loss_history()
