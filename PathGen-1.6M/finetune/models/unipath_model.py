from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig
from transformers import AutoTokenizer, CLIPModel


DEFAULT_CLIP_LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2")


class UniPathModel(nn.Module):
    """PathGen-CLIP with PEFT LoRA adapters for image-text semantic matching."""

    def __init__(
        self,
        clip_model_name: str,
        lora_rank: int = 32,
        lora_alpha: Optional[int] = None,
        lora_dropout: float = 0.05,
        lora_target_modules: Optional[List[str]] = None,
        **_: object,
    ) -> None:
        super().__init__()

        self.clip = CLIPModel.from_pretrained(clip_model_name)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(clip_model_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to load tokenizer for {clip_model_name}") from exc

        self.clip.requires_grad_(False)
        self.clip.logit_scale.requires_grad_(False)

        self.lora_rank = int(lora_rank)
        self.lora_alpha = int(lora_alpha if lora_alpha is not None else lora_rank)
        self.lora_dropout = float(lora_dropout)
        self.lora_target_modules = list(lora_target_modules or DEFAULT_CLIP_LORA_TARGETS)
        if self.lora_rank > 0:
            self.clip.add_adapter(
                LoraConfig(
                    r=self.lora_rank,
                    lora_alpha=self.lora_alpha,
                    lora_dropout=self.lora_dropout,
                    init_lora_weights="gaussian",
                    target_modules=self.lora_target_modules,
                )
            )

        self.vit_dim = self.clip.config.vision_config.hidden_size
        self.text_dim = self.clip.config.text_config.hidden_size
        self.projection_dim = self.clip.config.projection_dim
        self.sd_cross_attn_dim = 0

    def image_size(self) -> int:
        image_size = getattr(self.clip.config.vision_config, "image_size", 224)
        if isinstance(image_size, (tuple, list)):
            image_size = image_size[0]
        return int(image_size)

    def trainable_lora_parameters(self) -> list[nn.Parameter]:
        return [param for param in self.parameters() if param.requires_grad]

    def save_lora(self, path: str) -> None:
        self.clip.save_pretrained(path)
        self.tokenizer.save_pretrained(path)

    def encode_image(
        self,
        pixel_values: torch.Tensor,
        use_adapter: bool = True,
        normalize: bool = True,
    ) -> torch.Tensor:
        del use_adapter
        feat = self.clip.get_image_features(pixel_values=pixel_values)
        if normalize:
            feat = F.normalize(feat.float(), dim=-1).to(feat.dtype)
        return feat

    def encode_text(
        self,
        texts: List[str],
        device: torch.device,
        trainable: bool = True,
        project: bool = True,
        normalize: bool = True,
    ) -> torch.Tensor:
        del project
        tokens = self.tokenizer(
            list(texts),
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens.input_ids.to(device)
        attention_mask = tokens.attention_mask.to(device)
        if trainable:
            feat = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        else:
            with torch.no_grad():
                feat = self.clip.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
        if normalize:
            feat = F.normalize(feat.float(), dim=-1).to(feat.dtype)
        return feat

    def zero_shot_logits(
        self,
        pixel_values: torch.Tensor,
        texts: List[str],
        use_adapter: bool = True,
    ) -> torch.Tensor:
        image_embeds = self.encode_image(pixel_values, use_adapter=use_adapter, normalize=True)
        text_embeds = self.encode_text(texts, pixel_values.device, trainable=False, normalize=True)
        scale = self.clip.logit_scale.exp().to(dtype=image_embeds.dtype, device=image_embeds.device)
        return scale * image_embeds @ text_embeds.t()

    def forward(
        self,
        pixel_values: torch.Tensor,
        caption_texts: Optional[List[str]] = None,
        **_: object,
    ) -> Dict[str, torch.Tensor]:
        device = pixel_values.device
        image_embeds = self.encode_image(pixel_values, normalize=True)
        out: Dict[str, torch.Tensor] = {
            "image_embeds": image_embeds,
            # Compatibility alias for old evaluation code.
            "base_image_embeds": image_embeds,
        }
        if caption_texts is not None:
            text_embeds = self.encode_text(list(caption_texts), device, trainable=True, normalize=True)
            out["caption_embeds"] = text_embeds
            out["matching_text_embeds"] = text_embeds
        return out


def freeze_stage2_only_params(model: UniPathModel) -> int:
    del model
    return 0


def _gather_with_grad(features: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized()):
        return features
    world_size = dist.get_world_size()
    rank = dist.get_rank()
    gathered = [torch.zeros_like(features) for _ in range(world_size)]
    dist.all_gather(gathered, features)
    gathered[rank] = features
    return torch.cat(gathered, dim=0)


def semantic_matching_loss(
    image_feat: torch.Tensor,
    text_feat: torch.Tensor,
    temperature: float = 0.07,
    target_temperature: float = 0.07,
    target_features: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """MedCLIP-style semantic matching with text-similarity soft labels."""
    image = F.normalize(image_feat.float(), dim=-1)
    text = F.normalize(text_feat.float(), dim=-1)
    target = text if target_features is None else F.normalize(target_features.float(), dim=-1)

    image_all = _gather_with_grad(image)
    text_all = _gather_with_grad(text)
    target_all = _gather_with_grad(target.detach())

    logits_i2t = image @ text_all.t() / temperature
    logits_t2i = text @ image_all.t() / temperature

    with torch.no_grad():
        soft_targets = F.softmax(target.detach() @ target_all.t() / target_temperature, dim=-1)

    loss_i2t = -(soft_targets * F.log_softmax(logits_i2t, dim=-1)).sum(dim=-1).mean()
    loss_t2i = -(soft_targets * F.log_softmax(logits_t2i, dim=-1)).sum(dim=-1).mean()
    return 0.5 * (loss_i2t + loss_t2i)


def condition_alignment_loss(
    image_condition: torch.Tensor,
    text_condition: torch.Tensor,
) -> torch.Tensor:
    del image_condition, text_condition
    raise RuntimeError("condition_alignment_loss was removed in the LoRA-only training path.")
