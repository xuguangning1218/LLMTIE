import json
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from sklearn.metrics import r2_score
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from model.llmtie import load_checkpoint, save_checkpoint


def compute_metrics(targets, predictions):
    mae = np.mean(np.abs(predictions - targets))
    mse = np.mean((predictions - targets) ** 2)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, predictions)
    mape = np.mean(np.abs((targets - predictions) / (targets + 1e-8))) * 100
    metrics = {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2, "MAPE": mape}
    return {key: float(value) if np.isfinite(value) else None for key, value in metrics.items()}


class LLMTIETrainer:
    def __init__(self, model, dataloaders, args, printer=print):
        self.args = args
        self.printer = printer
        self.log_path = Path(args.log_path)
        self.best_checkpoint = self.log_path / "best_checkpoint.pt"
        vision_parameters = []
        other_parameters = []
        for name, parameter in model.named_parameters():
            if name.startswith(("gridsat_encoder.", "tigge_encoder.")):
                if not args.lora_vit_in_llama:
                    parameter.requires_grad_(False)
                vision_parameters.append(parameter)
            else:
                other_parameters.append(parameter)
        optimizer = torch.optim.Adam(
            [
                {"params": vision_parameters, "lr": args.learning_rate * args.vis_enc_lr_scale},
                {"params": other_parameters, "lr": args.learning_rate},
            ],
            lr=args.learning_rate,
        )
        if args.mode == "train":
            total_steps = args.num_epochs * len(dataloaders["train"])
            self.scheduler = get_linear_schedule_with_warmup(
                optimizer,
                num_training_steps=total_steps,
                num_warmup_steps=total_steps * args.warmup_ratio,
            )
            self.criterion = torch.nn.L1Loss()
        self.accelerator = Accelerator(mixed_precision=args.mixed_precision)
        self.model, self.optimizer = self.accelerator.prepare(model, optimizer)
        self.dataloaders = {
            name: self.accelerator.prepare(loader) for name, loader in dataloaders.items()
        }

    def train(self):
        train_loader = self.dataloaders["train"]
        val_loader = self.dataloaders["val"]
        best_loss = float("inf")
        epochs_without_improvement = 0
        trainable = sum(parameter.numel() for parameter in self.model.parameters() if parameter.requires_grad)
        self.printer(f"Training model with {trainable:,} trainable parameters.")

        for epoch in range(self.args.num_epochs):
            self.model.train()
            train_loss = 0.0
            batches = tqdm(train_loader, desc=f"Epoch {epoch + 1} training", leave=False)
            for inputs, target in batches:
                self.optimizer.zero_grad()
                loss = self.criterion(self.model(inputs), target)
                self.accelerator.backward(loss)
                self.optimizer.step()
                loss_value = loss.item()
                train_loss += loss_value
                batches.set_postfix(loss=loss_value, lr=self.optimizer.param_groups[1]["lr"])
                self.scheduler.step()
            train_loss /= len(train_loader)

            self.model.eval()
            validation_loss = 0.0
            with torch.no_grad():
                for inputs, target in tqdm(val_loader, desc="Validation", leave=False):
                    validation_loss += self.criterion(self.model(inputs), target).item()
            # Checkpoint selection uses the mean batch loss, including the final partial batch.
            validation_loss /= len(val_loader)
            self.printer(
                f"Epoch {epoch + 1}/{self.args.num_epochs}, "
                f"Train Loss: {train_loss:.4f}, Eval Loss: {validation_loss:.4f}"
            )

            if validation_loss < best_loss:
                best_loss = validation_loss
                epochs_without_improvement = 0
                save_checkpoint(
                    self.accelerator.unwrap_model(self.model),
                    self.optimizer,
                    epoch,
                    validation_loss,
                    best_loss,
                    self.best_checkpoint,
                )
                self.printer(f"Saved best checkpoint to {self.best_checkpoint}")
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self.args.patience:
                self.printer("Early stopping triggered.")
                break

    @torch.no_grad()
    def _evaluate(self, loader, name):
        self.printer(f"Evaluating {name} ({len(loader.dataset)} samples).")
        predictions = []
        targets = []
        for inputs, target in tqdm(loader, desc=f"Evaluating {name}", leave=False):
            predictions.append(self.model(inputs).view(-1).detach().cpu().numpy())
            targets.append(target.view(-1).cpu().numpy())
        return np.concatenate(targets), np.concatenate(predictions)

    def _load_evaluation_checkpoint(self, checkpoint):
        self.model = load_checkpoint(self.model, checkpoint, self.accelerator)
        self.model.eval()

    def _save_predictions(self, frame, targets, predictions, split):
        if len(predictions) != len(targets) or not np.array_equal(
            targets, frame["WIND_SPEED"].to_numpy(dtype=targets.dtype)
        ):
            raise ValueError(f"{split} predictions and targets must align with the observation order.")

        output = frame.assign(
            ESTIMATED_WIND_SPEED=predictions,
            MODEL_NAME="llmtie",
            TRAIN_SEED=self.args.seed,
            EXCLUDE_CURRENT_PRESSURE=self.args.exclude_current_pressure,
            SPLIT_MANIFEST_SHA256=self.args.split_manifest_sha256,
        )
        path = self.log_path / f"{split}_predictions_with_estimated_wind.csv"
        output.to_csv(path, index=False)
        self.printer(f"Saved predictions to {path}")

    def _replay_validation(self):
        loader = self.dataloaders.get("val")
        if loader is None or not len(loader.dataset):
            raise ValueError("LateFusion evaluation requires a nonempty validation set.")
        targets, predictions = self._evaluate(loader, "validation")
        self._save_predictions(loader.dataset.df, targets, predictions, "validation")

        # The archived validation metrics use signed float64 errors by wind band.
        error = predictions.astype(np.float64) - targets
        bands = {
            "all": targets >= 0,
            "lt34": targets < 34,
            "34_63": (targets >= 34) & (targets < 64),
            "64_95": (targets >= 64) & (targets < 96),
            "ge96": targets >= 96,
        }
        metrics = {}
        for band, selected in bands.items():
            values = error[selected]
            if values.size:
                metrics[band] = {
                    "N": int(values.size),
                    "MAE": float(np.abs(values).mean()),
                    "RMSE": float(np.sqrt(np.square(values).mean())),
                    "bias": float(values.mean()),
                }
        path = self.log_path / "validation_metrics.json"
        path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.printer(f"Saved metrics to {path}")

    def test(self):
        checkpoint = self.best_checkpoint if self.args.mode == "train" else Path(self.args.test_model_path)
        self._load_evaluation_checkpoint(checkpoint)
        self._replay_validation()
        self._load_evaluation_checkpoint(checkpoint)

        metrics = {}
        simpson = {}
        # Separate batches preserve the original year and Simpson inference results.
        for name, loader in sorted(self.dataloaders.items()):
            if loader is None or not len(loader.dataset):
                continue
            if name.startswith("test_simpson_"):
                label = name.removeprefix("test_simpson_")
                simpson[label] = compute_metrics(*self._evaluate(loader, name))
            elif name.startswith("test_") and name.removeprefix("test_").isdigit():
                label = int(name.removeprefix("test_"))
                metrics[label] = compute_metrics(*self._evaluate(loader, name))

        full_loader = self.dataloaders["test_all"]
        targets, predictions = self._evaluate(full_loader, "test_all")
        frame = full_loader.dataset.df
        self._save_predictions(frame, targets, predictions, "test")

        metrics["all"] = compute_metrics(targets, predictions)
        basin_labels = frame["BASIN"].fillna("N_A")
        metrics["basin"] = {}
        for label in basin_labels.unique():
            indices = np.flatnonzero(basin_labels.eq(label).to_numpy(dtype=bool))
            metrics["basin"][label] = compute_metrics(targets[indices], predictions[indices])
        if simpson:
            metrics["simpson"] = simpson

        metrics_path = self.log_path / "test_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.printer(f"Saved metrics to {metrics_path}")
        self.printer(f"Test MAE: {metrics['all']['MAE']}, RMSE: {metrics['all']['RMSE']}")
        return metrics
