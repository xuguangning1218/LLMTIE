"""Joint GridSat and TIGGE ViT pretraining model."""

import torch
from torch import nn
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor


CLS_BRANCHES = ("gridsat", "tigge")
CLS_STD_FLOOR = 1e-6


class DualViTRegressor(nn.Module):
    def __init__(self, init_dir):
        super().__init__()
        source = str(init_dir)
        self.vit_config = ViTConfig.from_pretrained(source, local_files_only=True)
        self.processor = ViTImageProcessor.from_pretrained(
            source, do_rescale=False, local_files_only=True
        )
        hidden_size = self.vit_config.hidden_size
        self.vit1 = ViTForImageClassification.from_pretrained(source, local_files_only=True)
        self.vit1.initialize_weights()
        self.vit2 = ViTForImageClassification.from_pretrained(source, local_files_only=True)
        self.vit2.initialize_weights()
        self.fusion = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.BatchNorm1d(hidden_size),
            nn.ReLU(),
        )
        self.predict_head = nn.Linear(hidden_size, 1)

        self.cls_norm_active = False
        self.register_buffer("cls_norm_enabled", torch.tensor(False))
        for branch in CLS_BRANCHES:
            self.register_buffer(f"{branch}_cls_mean", torch.zeros(hidden_size, dtype=torch.float32))
            self.register_buffer(f"{branch}_cls_std", torch.ones(hidden_size, dtype=torch.float32))
        self.register_load_state_dict_post_hook(self._restore_cls_norm_status)

    def _restore_cls_norm_status(self, _module, _incompatible_keys):
        self.cls_norm_active = bool(self.cls_norm_enabled.item())

    @torch.no_grad()
    def enable_cls_standardization(self, stats):
        """Standardize both CLS vectors and preserve the current fusion function."""
        if self.cls_norm_active:
            raise ValueError("CLS standardization is already enabled")
        if set(stats) != set(CLS_BRANCHES):
            raise ValueError(f"Expected CLS statistics for {CLS_BRANCHES}")

        fusion = self.fusion[0]
        hidden_size = self.vit_config.hidden_size
        device = fusion.weight.device
        validated = {}
        for branch, (mean, std) in stats.items():
            mean = mean.to(device=device, dtype=torch.float32)
            std = std.to(device=device, dtype=torch.float32)
            if mean.shape != (hidden_size,) or std.shape != (hidden_size,):
                raise ValueError(f"Invalid CLS statistic shape for {branch}")
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std < 0).any():
                raise ValueError(f"Invalid CLS statistic values for {branch}")
            validated[branch] = mean, std.clamp_min(CLS_STD_FLOOR)

        with torch.autocast(device_type=device.type, enabled=False):
            for index, branch in enumerate(CLS_BRANCHES):
                mean, std = validated[branch]
                start = index * hidden_size
                weight = fusion.weight[:, start:start + hidden_size]
                fusion.bias.add_(weight.float() @ mean)
                weight.mul_(std)
                getattr(self, f"{branch}_cls_mean").copy_(mean)
                getattr(self, f"{branch}_cls_std").copy_(std)
        self.cls_norm_enabled.fill_(True)
        self.cls_norm_active = True
        return fusion.weight, fusion.bias

    def encode_cls(self, inputs):
        image = inputs["image"].repeat(1, 3, 1, 1)
        tigge = inputs["tigge"]
        pixels = self.processor(images=image, return_tensors="pt", do_rescale=False)["pixel_values"]
        outputs = self.vit1(
            pixel_values=pixels.to(next(self.vit1.parameters()).device), output_hidden_states=True
        )
        gridsat_cls = outputs.hidden_states[-1][:, 0, :]

        pixels = self.processor(images=tigge, return_tensors="pt")["pixel_values"]
        outputs = self.vit2(
            pixel_values=pixels.to(next(self.vit2.parameters()).device), output_hidden_states=True
        )
        tigge_cls = outputs.hidden_states[-1][:, 0, :]
        return gridsat_cls, tigge_cls

    def forward(self, inputs):
        gridsat_cls, tigge_cls = self.encode_cls(inputs)
        if self.cls_norm_active:
            gridsat_cls = (gridsat_cls.float() - self.gridsat_cls_mean) / self.gridsat_cls_std
            tigge_cls = (tigge_cls.float() - self.tigge_cls_mean) / self.tigge_cls_std
        features = self.fusion(torch.cat([gridsat_cls, tigge_cls], dim=1))
        return self.predict_head(features)
