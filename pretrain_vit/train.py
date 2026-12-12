"""Jointly pretrain the GridSat and TIGGE ViT encoders."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import platform
import random
from shutil import copyfile

import numpy as np
import torch
from torch.nn.functional import l1_loss
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from utils.config import project_path

BRANCHES = ("gridsat", "tigge")
CONFIG_FILES = ("config.json", "preprocessor_config.json")


def seed_training(seed):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for inputs, target in tqdm(loader, desc="Training" if training else "Validation"):
            inputs = {name: value.to(device) for name, value in inputs.items()}
            target = target.to(device)
            if training:
                optimizer.zero_grad()
            loss = l1_loss(model(inputs), target)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item()
    # The historical validation score weights the final short batch equally.
    return total / len(loader)


@torch.no_grad()
def fit_pretraining_cls(model, train_loader, optimizer, device, seed):
    # The calibration pass keeps the tail and uses its own RNG stream.
    loader = DataLoader(
        train_loader.dataset,
        batch_size=train_loader.batch_size,
        num_workers=train_loader.num_workers,
        pin_memory=train_loader.pin_memory,
        generator=torch.Generator().manual_seed(seed),
    )
    moments = {
        branch: torch.zeros((2, model.vit_config.hidden_size), dtype=torch.float64, device=device)
        for branch in BRANCHES
    }
    model.eval()
    count = 0
    for inputs, _ in tqdm(loader, desc="Fitting pretraining CLS statistics"):
        inputs = {name: value.to(device) for name, value in inputs.items()}
        for branch, features in zip(BRANCHES, model.encode_cls(inputs), strict=True):
            features = features.double()
            moments[branch][0].add_(features.sum(dim=0))
            moments[branch][1].add_(features.square().sum(dim=0))
        count += len(inputs["image"])
    if not count or count != len(loader.dataset):
        raise ValueError("CLS normalization must cover every training observation")

    stats = {}
    for branch, (total, squared_total) in moments.items():
        mean = total / count
        std = (squared_total / count - mean.square()).clamp_min(0).sqrt()
        stats[branch] = (mean.float(), std.float())
    for parameter in model.enable_cls_standardization(stats):
        optimizer.state.pop(parameter, None)
    print(f"Enabled both CLS standardizations using {count} training observations", flush=True)


def train(model, train_loader, val_loader, optimizer, device, seed, settings, checkpoint):
    best_loss = float("inf")
    stale = 0
    warmup = settings["cls_warmup_epochs"]
    for epoch in range(settings["epochs"]):
        if epoch == warmup:
            fit_pretraining_cls(model, train_loader, optimizer, device, seed)
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch + 1} | train L1 {train_loss:.6f} | validation L1 {val_loss:.6f}", flush=True)
        if epoch < warmup:
            continue
        if val_loss < best_loss:
            best_loss = val_loss
            stale = 0
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch, "eval_loss": val_loss}, temporary)
            temporary.replace(checkpoint)
        else:
            stale += 1
            if stale >= settings["patience"]:
                break
    if not checkpoint.is_file():
        raise RuntimeError("Pretraining did not produce a best checkpoint with CLS normalization.")


def export_encoders(checkpoint, init_dir, data, device):
    from .fit_cls_stats import fit_exported_encoders

    best = torch.load(checkpoint, map_location="cpu", weights_only=True)
    staging = checkpoint.parent / ".encoders"
    staging.mkdir()
    for name in CONFIG_FILES:
        copyfile(init_dir / name, staging / name)
    for index, branch in enumerate(BRANCHES, start=1):
        prefix = f"vit{index}."
        weights = {
            "vit." + key.removeprefix(prefix): tensor
            for key, tensor in best["model_state_dict"].items()
            if key.startswith(prefix)
        }
        if not weights:
            raise ValueError(f"Best checkpoint has no {branch} encoder weights")
        torch.save(weights, staging / f"vit-base-patch16-224-{branch}-pretrained.pth")

    epoch, loss = best["epoch"] + 1, best["eval_loss"]
    del best, weights
    for name, payload in fit_exported_encoders(data, staging, device).items():
        (staging / name).write_bytes(payload)
    output = checkpoint.parent / "encoders"
    staging.rename(output)
    return output, epoch, loss


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/pretrain_vit.yaml", help="ViT pretraining YAML")
    args = parser.parse_args(argv)
    with project_path(args.config).open(encoding="utf-8") as stream:
        recipe = yaml.safe_load(stream)
    settings = recipe["training"]
    if not 0 <= settings["cls_warmup_epochs"] < settings["epochs"]:
        parser.error("epochs must include at least one epoch after cls_warmup_epochs")

    init_dir = project_path(recipe["init_dir"])
    for name in (*CONFIG_FILES, "model.safetensors"):
        if not (init_dir / name).is_file():
            parser.error(f"Missing ViT initialization file {init_dir / name}. See the README download command.")
    if not torch.cuda.is_available():
        parser.error("Pretraining requires a visible CUDA GPU.")

    from .dataset import load_datasets
    from .model import DualViTRegressor

    device = torch.device("cuda:0")
    data = {name: project_path(path) for name, path in recipe["data"].items()}
    seed = recipe["seed"]
    seed_training(seed)
    model = DualViTRegressor(init_dir).to(device)
    train_set, val_set = load_datasets(data)
    # The original training and validation iterators use the global Torch RNG.
    loader_options = {"num_workers": settings["workers"], "pin_memory": True}
    train_loader = DataLoader(
        train_set, batch_size=settings["batch_size"], shuffle=True, drop_last=True, **loader_options
    )
    val_loader = DataLoader(val_set, batch_size=settings["eval_batch_size"], shuffle=False, **loader_options)
    if not len(train_loader) or not len(val_loader):
        parser.error("The splits must provide at least one training batch and one validation batch")
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = project_path(recipe["output_dir"]) / timestamp
    run_dir.mkdir(parents=True)
    metadata = {
        "configuration": recipe,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pillow": version("Pillow"),
            "transformers": version("transformers"),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "gpu": torch.cuda.get_device_name(device),
        },
    }
    metadata_path = run_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Pretraining on {len(train_set)} observations and validating on {len(val_set)} | {run_dir}", flush=True)

    checkpoint = run_dir / "best_checkpoint.pt"
    train(model, train_loader, val_loader, optimizer, device, seed, settings, checkpoint)
    del model, optimizer
    output, epoch, loss = export_encoders(checkpoint, init_dir, data, device)
    metadata.update(best_epoch=epoch, validation_l1=loss)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Exported both encoders and LLMTIE CLS statistics from epoch {epoch} to {output}", flush=True)


if __name__ == "__main__":
    main()
