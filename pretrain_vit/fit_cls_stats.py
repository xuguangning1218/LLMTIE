"""Fit the downstream LLMTIE CLS statistics for exported vision encoders."""

import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from utils.dataset import _load_splits, _relative_image_path


_STD_FLOOR = 1e-6


def _training_paths(data):
    observations = data["observations"]
    manifest_path = data["split_manifest"]
    splits, _ = _load_splits(observations, manifest_path, use_text=False)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))

    # The calibration sums follow the original CSV order, including the last batch.
    frame = pd.read_csv(observations, usecols=["SID", "YEAR", "PATH"])
    selected = frame["SID"].astype("string").str.strip().isin(manifest["sids"]["train"])
    selected &= pd.to_numeric(frame["YEAR"], errors="raise").between(*manifest["years"]["train"])
    paths = frame.loc[selected, "PATH"].tolist()
    if not paths or len(paths) != len(splits["train"]) or any(
        not isinstance(path, str) or not path.strip() for path in paths
    ):
        raise ValueError("The training split must contain one image path per observation.")
    return [_relative_image_path(path) for path in paths], manifest["split_seed"]


class _CalibrationImages(Dataset):
    def __init__(self, root, paths, kind):
        self.root = Path(root)
        self.paths = paths
        self.kind = kind

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.root / self.paths[index]
        image = np.load(path, allow_pickle=False)
        if self.kind == "gridsat":
            image = image[:1]
            if image.ndim != 3 or image.shape[0] != 1:
                raise ValueError(f"Expected a channel-first GridSat array: {path}")
            low, high = image.min(), image.max()
            image = (image - low) / (high - low)
            result = torch.tensor(image, dtype=torch.float32).repeat(3, 1, 1)
        else:
            image = image.astype(np.float32)
            if image.ndim != 3 or image.shape[0] != 3:
                raise ValueError(f"Expected three channel-first TIGGE fields: {path}")
            low, high = image.min(axis=(1, 2)), image.max(axis=(1, 2))
            for channel in range(3):
                image[channel] = (image[channel] - low[channel]) / (high[channel] - low[channel])
            result = torch.tensor(image, dtype=torch.float32)
        if not torch.isfinite(result).all():
            raise ValueError(f"Nonfinite {self.kind} image values after normalization: {path}")
        return result


class _CalibrationCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, images):
        return self.processor(images=torch.stack(images), return_tensors="pt")["pixel_values"]


@torch.no_grad()
def _fit_cls_stats(encoder, loader, device):
    total = torch.zeros(encoder.config.hidden_size, dtype=torch.float64)
    squared_total = torch.zeros_like(total)
    count = 0
    encoder.eval()
    for pixels in loader:
        pixels = pixels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            cls = encoder(pixels)
        values = cls.to(device="cpu", dtype=torch.float64)
        total += values.sum(dim=0)
        squared_total += values.square().sum(dim=0)
        count += len(values)
    if not count or count != len(loader.dataset):
        raise ValueError("CLS statistics must cover every training observation.")

    mean = total / count
    std = (squared_total / count - mean.square()).clamp_min(0).sqrt()
    if not (torch.isfinite(mean).all() and torch.isfinite(std).all()):
        raise ValueError("CLS statistics contain nonfinite values.")
    return {
        "method": "fixed_train_per_dimension_zscore",
        "observations": count,
        "std_floor": _STD_FLOOR,
        "clamped_dimensions": int((std < _STD_FLOOR).sum()),
        "mean": mean.float().tolist(),
        "std": std.clamp_min(_STD_FLOOR).float().tolist(),
    }


def fit_exported_encoders(data, export_dir, device):
    """Return both calibration JSON payloads, keyed by destination file name."""
    from model.llmtie import VisionEncoder

    paths, seed = _training_paths(data)
    export_dir = Path(export_dir)
    device = torch.device(device)
    context = "fork" if "fork" in multiprocessing.get_all_start_methods() else None
    payloads = {}
    torch.manual_seed(seed)
    with torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=False,
        deterministic=True,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        for kind in ("gridsat", "tigge"):
            print(f"Fitting {kind} CLS statistics on {len(paths)} training observations", flush=True)
            checkpoint = export_dir / f"vit-base-patch16-224-{kind}-pretrained.pth"
            encoder = VisionEncoder(export_dir, checkpoint, use_lora=True).to(device)
            loader = DataLoader(
                _CalibrationImages(data[kind], paths, kind),
                batch_size=64,
                shuffle=False,
                drop_last=False,
                num_workers=4,
                pin_memory=True,
                multiprocessing_context=context,
                collate_fn=_CalibrationCollator(encoder.processor),
            )
            stats = _fit_cls_stats(encoder, loader, device)
            payload = json.dumps(stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            payloads[f"{kind}_cls_norm.json"] = payload.encode("utf-8")
            del encoder, loader
    return payloads
