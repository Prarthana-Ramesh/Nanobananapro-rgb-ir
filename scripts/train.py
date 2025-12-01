"""
Main training script.

Usage:
accelerate launch scripts/train.py --config configs/config.yaml
"""

import os
import yaml
import math
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformers import AutoTokenizer
from diffusers import (
    AutoencoderKL,
    UNet2DConditionModel,
    DDPMScheduler,
    ControlNetModel,
    StableDiffusionPipeline,
    DiffusionPipeline,
)
from diffusers.optimization import get_scheduler
from accelerate import Accelerator
from datasets import load_metric

from src.dataset import PairedRGBIRDataset
from src.utils import save_image_tensor

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def collate_fn(batch):
    rgb = torch.stack([b["rgb"] for b in batch])
    ir = torch.stack([b["ir"] for b in batch])
    return {"rgb": rgb, "ir": ir}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/config.yaml")
    args = parser.parse_args()
    conf = load_config(args.config)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    accelerator = Accelerator(mixed_precision=conf["training"]["mixed_precision"])
    print("Using device:", device)
    # load pretrained pipeline
    pipeline_id = conf["model"]["pretrained_pipeline"]
    print("Loading pipeline:", pipeline_id)
    pipe = DiffusionPipeline.from_pretrained(pipeline_id, torch_dtype=torch.float16 if conf["training"]["mixed_precision"]=="fp16" else torch.float32)
    # We will use its components: vae, unet, scheduler, tokenizer (if any) etc.
    vae = pipe.vae
    unet = pipe.unet
    scheduler = pipe.scheduler

    # optionally attach a ControlNet (if pipeline has one already, use it)
    controlnet = None
    if hasattr(pipe, "controlnet") and pipe.controlnet is not None:
        controlnet = pipe.controlnet
        print("Found existing controlnet in pipeline.")
    elif conf["model"]["controlnet_base"] is not None:
        controlnet = ControlNetModel.from_pretrained(conf["model"]["controlnet_base"])
        print("Loaded controlnet base from config.")
    else:
        print("No ControlNet used by default. You can set model.controlnet_base in config to use one.")

    # dataset
    dataset = PairedRGBIRDataset(conf["data"]["rgb_dir"], conf["data"]["ir_dir"], resolution=conf["training"]["resolution"])
    dataloader = DataLoader(dataset, batch_size=conf["training"]["train_batch_size"], shuffle=True, num_workers=4, collate_fn=collate_fn)

    # optimizer - separate param groups
    unet_params = list(unet.parameters())
    param_groups = [{"params": unet_params, "lr": conf["training"]["learning_rate_unet"]}]
    if controlnet is not None:
        param_groups.append({"params": controlnet.parameters(), "lr": conf["training"]["learning_rate_controlnet"]})

    optimizer = torch.optim.AdamW(param_groups, betas=(conf["optim"]["adam_beta1"], conf["optim"]["adam_beta2"]), weight_decay=conf["optim"]["weight_decay"])

    # Prepare with accelerator
    if controlnet is not None:
        unet, controlnet, optimizer, dataloader = accelerator.prepare(unet, controlnet, optimizer, dataloader)
    else:
        unet, optimizer, dataloader = accelerator.prepare(unet, optimizer, dataloader)

    # training setup
    noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

    global_step = 0
    max_train_steps = conf["training"]["max_train_steps"]
    gradient_accumulation_steps = conf["training"]["gradient_accumulation_steps"]
    output_dir = Path(conf["training"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    # optionally freeze vae and text_encoder if present
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    # Put models in train mode
    unet.train()
    if controlnet is not None:
        controlnet.train()

    accelerator.print("Starting training for", max_train_steps, "steps")
    progress_bar = tqdm(total=max_train_steps, disable=not accelerator.is_local_main_process)

    for epoch in range(999999):  # we'll break when steps exhausted
        for batch in dataloader:
            rgb = batch["rgb"].to(accelerator.device)
            ir = batch["ir"].to(accelerator.device)

            # encode target images to latents using VAE
            with torch.no_grad():
                ir_latents = vae.encode((ir * 0.5 + 0.5)).latent_dist.sample() * vae.config.scaling_factor

            # sample noise and timesteps
            batch_size = ir_latents.shape[0]
            noise = torch.randn_like(ir_latents)
            timesteps = torch.randint(0, noise_scheduler.num_train_timesteps, (batch_size,), device=ir_latents.device).long()
            noisy_latents = noise_scheduler.add_noise(ir_latents, noise, timesteps)

            # prepare conditioning: use rgb images as control image (passed to ControlNet)
            # If you don't use ControlNet, you can instead pass rgb via encoder_hidden_states (text-like) but here we use controlnet
            control_image = rgb  # 3xHxW normalized

            # forward: predict noise with unet (with controlnet guidance if present)
            if controlnet is not None:
                # run controlnet forward to get conditioned features for unet
                down_block_res_samples, mid_block_res_sample = controlnet(control_image, timesteps).to_tuple()
                # The unet forward in diffusers expects controlnet embedded via pipe; here we call unet directly:
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=None, down_block_additional_residuals=down_block_res_samples, mid_block_additional_residual=mid_block_res_sample).sample
            else:
                model_pred = unet(noisy_latents, timesteps, encoder_hidden_states=None).sample

            loss = torch.nn.functional.mse_loss(model_pred, noise)

            accelerator.backward(loss)
            if (global_step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
            global_step += 1

            if accelerator.is_local_main_process:
                progress_bar.update(1)
                progress_bar.set_description(f"loss {loss.item():.4f}")

            # checkpointing
            if global_step % conf["training"]["save_steps"] == 0 or global_step >= max_train_steps:
                accelerator.wait_for_everyone()
                save_path = output_dir / f"checkpoint-{global_step}"
                save_path.mkdir(parents=True, exist_ok=True)
                unet_to_save = accelerator.unwrap_model(unet)
                unet_to_save.save_pretrained(str(save_path / "unet"))
                if controlnet is not None:
                    controlnet_to_save = accelerator.unwrap_model(controlnet)
                    controlnet_to_save.save_pretrained(str(save_path / "controlnet"))
                if accelerator.is_main_process:
                    print("Saved checkpoint to", save_path)

            if global_step >= max_train_steps:
                break
        if global_step >= max_train_steps:
            break

    accelerator.print("Training finished. Saving final model.")
    accelerator.wait_for_everyone()
    final_dir = output_dir / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    unet_to_save = accelerator.unwrap_model(unet)
    unet_to_save.save_pretrained(str(final_dir / "unet"))
    if controlnet is not None:
        accelerator.unwrap_model(controlnet).save_pretrained(str(final_dir / "controlnet"))
    print("Saved final model to", final_dir)

if __name__ == "__main__":
    main()
