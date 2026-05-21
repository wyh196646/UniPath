from __future__ import annotations

import logging
from typing import List

import numpy as np
import torch
import torch.nn as nn
from diffusers import AutoencoderKL, UNet2DConditionModel
from PIL import Image


log = logging.getLogger(__name__)


def get_unet_xattn_params(unet: UNet2DConditionModel) -> List[nn.Parameter]:
    """
    Return value/key projection parameters from UNet cross-attention blocks.

    Training only cross-attention conditioning parameters keeps the diffusion
    branch close to the paper intent while avoiding full UNet fine-tuning cost.
    """
    params = []
    for _, module in unet.named_modules():
        if not (hasattr(module, "to_k") and hasattr(module, "to_v")):
            continue
        if (
            hasattr(module, "to_q")
            and hasattr(module.to_k, "in_features")
            and hasattr(module.to_q, "in_features")
            and module.to_k.in_features != module.to_q.in_features
        ):
            params.extend(list(module.to_k.parameters()))
            params.extend(list(module.to_v.parameters()))

    if params:
        return params

    log.warning("No x-attn layers detected; falling back to all UNet attention key/value params.")
    for _, module in unet.named_modules():
        if hasattr(module, "to_k") and hasattr(module, "to_v"):
            params.extend(list(module.to_k.parameters()))
            params.extend(list(module.to_v.parameters()))
    return params


def get_unet_trainable_params(unet: UNet2DConditionModel, scope: str = "xattn") -> List[nn.Parameter]:
    """Select the UNet parameter subset to tune during Stage-2 diffusion training."""
    scope = scope.lower()
    if scope == "full":
        return list(unet.parameters())
    if scope == "xattn_kv":
        return get_unet_xattn_params(unet)
    if scope != "xattn":
        raise ValueError(f"Unknown UNet train scope: {scope}. Use xattn, xattn_kv, or full.")

    params: list[nn.Parameter] = []
    for _, module in unet.named_modules():
        if not (
            hasattr(module, "to_q")
            and hasattr(module, "to_k")
            and hasattr(module, "to_v")
            and hasattr(module.to_k, "in_features")
            and hasattr(module.to_q, "in_features")
            and module.to_k.in_features != module.to_q.in_features
        ):
            continue
        params.extend(list(module.to_q.parameters()))
        params.extend(list(module.to_k.parameters()))
        params.extend(list(module.to_v.parameters()))
        if hasattr(module, "to_out"):
            for layer in module.to_out:
                if isinstance(layer, nn.Module):
                    params.extend(list(layer.parameters()))

    if not params:
        log.warning("No cross-attention layers detected for scope=xattn; falling back to xattn_kv.")
        return get_unet_xattn_params(unet)
    return params


def vae_scale_factor(vae: AutoencoderKL) -> int:
    channels = getattr(vae.config, "block_out_channels", None)
    if channels:
        return 2 ** (len(channels) - 1)
    return 8


def pil_from_latents(latents: torch.Tensor, vae: AutoencoderKL) -> list[Image.Image]:
    latents = latents / vae.config.scaling_factor
    images = vae.decode(latents).sample
    images = (images / 2 + 0.5).clamp(0, 1)
    images = images.detach().float().cpu().permute(0, 2, 3, 1).numpy()
    images = (images * 255).round().astype(np.uint8)
    return [Image.fromarray(image) for image in images]


@torch.no_grad()
def sample_unipath_conditioned_images(
    unet: UNet2DConditionModel,
    vae: AutoencoderKL,
    scheduler,
    encoder_hidden_states: torch.Tensor,
    num_images: int = 1,
    num_inference_steps: int = 30,
    guidance_scale: float = 7.0,
    height: int = 512,
    width: int = 512,
    generator: torch.Generator | None = None,
) -> list[Image.Image]:
    """
    Sample images from UniPath condition tokens without an SD text encoder.

    encoder_hidden_states must already be the direct UniPath condition sequence:
        [B, N, cross_attention_dim], where N is normally the CLIP tokenizer
        max length (77) for caption-aligned interactive tokens.

    Classifier-free guidance uses an all-zero unconditional condition with the
    same token shape, so no negative prompt or diffusion text encoder is needed.
    """
    if encoder_hidden_states.ndim != 3:
        raise ValueError(
            "encoder_hidden_states must have shape [B, N, D], "
            f"got {tuple(encoder_hidden_states.shape)}"
        )
    if num_images < 1:
        raise ValueError(f"num_images must be >= 1, got {num_images}")

    unet_param = next(unet.parameters())
    vae_param = next(vae.parameters())
    device = unet_param.device
    dtype = unet_param.dtype
    vae_dtype = vae_param.dtype

    cond = encoder_hidden_states.to(device=device, dtype=dtype)
    if cond.shape[0] == 1 and num_images > 1:
        cond = cond.repeat(num_images, 1, 1)
    elif cond.shape[0] > 1 and num_images > 1:
        cond = cond.repeat_interleave(num_images, dim=0)

    batch_size = cond.shape[0]
    scale_factor = vae_scale_factor(vae)
    latent_h = height // scale_factor
    latent_w = width // scale_factor
    if latent_h <= 0 or latent_w <= 0:
        raise ValueError(f"height/width too small for VAE scale factor {scale_factor}: {height}x{width}")

    scheduler.set_timesteps(num_inference_steps, device=device)
    latents = torch.randn(
        (
            batch_size,
            unet.config.in_channels,
            latent_h,
            latent_w,
        ),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    latents = latents * scheduler.init_noise_sigma

    use_cfg = guidance_scale is not None and guidance_scale > 1.0
    uncond = torch.zeros_like(cond)

    for timestep in scheduler.timesteps:
        if use_cfg:
            latent_model_input = torch.cat([latents, latents], dim=0)
            hidden_states = torch.cat([uncond, cond], dim=0)
        else:
            latent_model_input = latents
            hidden_states = cond

        latent_model_input = scheduler.scale_model_input(latent_model_input, timestep)
        noise_pred = unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=hidden_states,
        ).sample

        if use_cfg:
            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + guidance_scale * (noise_cond - noise_uncond)

        latents = scheduler.step(noise_pred, timestep, latents).prev_sample

    return pil_from_latents(latents.to(device=vae_param.device, dtype=vae_dtype), vae)
