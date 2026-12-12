"""Train or evaluate llmtie from a local YAML recipe."""

import argparse
from datetime import datetime, timezone
import json
import os
import random


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("train", "test"))
    parser.add_argument("--config", default="configs/llmtie.yaml", help="Path to the YAML recipe")
    parser.add_argument("--variant", help="Training variant (default: full). See scripts/train.sh --help.")
    parser.add_argument("--seed", type=int, help="Training seed or published checkpoint seed (default: 42)")
    parser.add_argument("--checkpoint", help="Evaluate a local checkpoint and its run_metadata.json")
    parser.add_argument("--output-dir", help="Base directory for output files")
    args = parser.parse_args()
    if args.mode == "train" and args.checkpoint:
        parser.error("--checkpoint requires --mode test")
    if args.mode == "test" and args.variant is not None:
        parser.error("--variant requires --mode train. Test a trained variant with --checkpoint.")
    return parser, args


def run(args):
    import numpy as np
    import torch

    from model.llmtie import LLMTIE, configure_model
    from utils.config import checkpoint_identity, file_sha256
    from utils.dataset import DataLoaderBuilder
    from utils.trainer import LLMTIETrainer

    if torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("LLMTIE requires one visible CUDA GPU. Select it with CUDA_VISIBLE_DEVICES.")
    args.device = torch.device("cuda:0")

    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    expected_identity = checkpoint_identity(args)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parent = args.output_dir if args.mode == "train" else args.output_dir / "evaluation"
    args.log_path = parent / args.variant / f"seed{args.seed}" / timestamp
    args.log_path.mkdir(parents=True, exist_ok=False)
    print(f"Outputs: {args.log_path}", flush=True)

    builder = DataLoaderBuilder(args)
    model = LLMTIE(args).to(args.device)
    configure_model(model, args, builder.train_samples, expected_identity=expected_identity)
    dataloaders = builder.build(model.llama_tokenizer, model.llmtie_worker_image_processors)
    trainer = LLMTIETrainer(model, dataloaders, args, print)

    if args.mode == "train":
        trainer.train()
        metadata = {
            "model": "llmtie",
            "variant": args.variant,
            "configuration": args.configuration,
            "backbone_identity": model.backbone_identity,
            "checkpoint_sha256": file_sha256(args.log_path / "best_checkpoint.pt"),
            "split_manifest_sha256": args.split_manifest_sha256,
        }
        (args.log_path / "run_metadata.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    trainer.test()
    if args.mode == "test":
        evaluation = args.configuration["evaluation"]
        replay = {
            "model": "llmtie",
            "checkpoint": str(args.test_model_path),
            "checkpoint_sha256": args.checkpoint_sha256,
            "backbone_identity": expected_identity,
            "seed": args.seed,
            "exclude_current_pressure": args.exclude_current_pressure,
            "eval_batch_size": args.eval_batch_size,
            "evaluation": {key: evaluation[key] for key in ("mixed_precision", "grouping")},
            "split_manifest_sha256": args.split_manifest_sha256,
        }
        (args.log_path / "replay_manifest.json").write_text(
            json.dumps(replay, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )


def main():
    parser, cli = parse_args()
    from utils.config import check_assets, read_config

    try:
        args = read_config(
            cli.config, mode=cli.mode, variant=cli.variant,
            checkpoint_path=cli.checkpoint, output_dir=cli.output_dir, seed=cli.seed,
        )
        check_assets(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))

    run(args)


if __name__ == "__main__":
    main()
