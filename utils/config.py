"""Read the public recipe and resolve paths for the selected run."""

from argparse import Namespace
import hashlib
import json
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LATE_FUSION = "two_branch_late_fusion"
MODALITIES = ("textual", "gridsat", "tigge")


def project_path(value):
    return (PROJECT_ROOT / Path(value).expanduser()).resolve()


def _archive_settings(inference):
    if (inference["schema_version"] != 1 or inference["model"]["variant"] != "late_fusion"
            or inference["backbone_identity"].get("regression_variant") != LATE_FUSION):
        raise ValueError("The archived checkpoint must use the LLMTIE late-fusion model.")
    recorded = inference["args"]
    if recorded["llmtie_fast_image_processor"] is not False or recorded["use_accelerator"] is not True:
        raise ValueError("LLMTIE replay requires the slow ViT processor and Accelerate.")
    archived_inputs = inference["input"]
    if archived_inputs["rag_version"] != "RAGv3":
        raise ValueError("LLMTIE replay requires RAGv3 inputs.")
    if (archived_inputs.get("current_text_mode", "full") != "full"
            or archived_inputs.get("mask_historical_intensity", False)):
        raise ValueError("The checkpoint uses a diagnostic prompt outside the LLMTIE recipe.")
    inputs = {
        "use_role_setting": recorded["use_role_setting_in_fusion_prompt"],
        "include_current_pressure": not recorded["exclude_current_pressure"],
        "current_description_copies": archived_inputs["current_description_copies"],
        "prompt_padding_id": archived_inputs["prompt_padding_id"],
        "single_output_instruction": archived_inputs["single_output_instruction"],
        "include_historical_discussion": archived_inputs["include_historical_discussion"],
    }
    model = {
        "modalities": recorded["llama_modality"].partition(";")[0].split("|"),
        "language_lora_rank": recorded["llama_lora_r"],
        "vision_lora": recorded["lora_vit_in_llama"],
        "quantization_bit": recorded["quantization_bit"],
    }
    evaluation = {**inference["evaluation"], "batch_size": recorded["eval_batch_size"]}
    return recorded["seed"], model, inputs, evaluation


def read_config(config_path, *, mode, variant, checkpoint_path, output_dir, seed=None):
    with project_path(config_path).open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    checkpoints = config["checkpoints"]
    data = config["data"]
    metadata = None
    inference = None
    checkpoint = None
    checkpoint_sha256 = None
    selected_seed = config["seed"] if seed is None else seed
    model = config["model"]
    inputs = config["input"]
    training = config["training"]
    evaluation = config["evaluation"]
    variant = variant or "full"

    if mode == "train":
        variants = config["variants"]
        if variant not in variants:
            raise ValueError(f"Unknown training variant {variant!r}. See scripts/train.sh --help.")
        model = {**model, **variants[variant]}
    else:
        published = None
        if checkpoint_path is None:
            published = checkpoints["published"].get(selected_seed)
            if published is None:
                choices = ", ".join(map(str, sorted(checkpoints["published"])))
                raise ValueError(f"No published checkpoint for seed {selected_seed}. Available seeds: {choices}.")
            checkpoint_path = published["path"]
        checkpoint = project_path(checkpoint_path)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. See the README model layout.")
        # Locate metadata beside the supplied checkpoint, including symlink entry points.
        checkpoint_entry = PROJECT_ROOT / Path(checkpoint_path).expanduser()
        metadata_path = checkpoint_entry.parent / "run_metadata.json"
        with metadata_path.open(encoding="utf-8") as stream:
            metadata = json.load(stream)

        if "inference_config" in metadata:
            inference = metadata["inference_config"]
            recorded_seed, archived_model, archived_inputs, archived_eval = _archive_settings(inference)
            checkpoint_sha256 = inference["checkpoint_sha256"]
            if published is not None and (
                checkpoint_sha256 != published["sha256"]
                or (archived_model, archived_inputs, archived_eval) != (model, inputs, evaluation)
            ):
                raise ValueError(f"The metadata at {metadata_path} does not match the published recipe.")
            model, inputs, evaluation = archived_model, archived_inputs, archived_eval
        elif published is None and "configuration" in metadata:
            saved = metadata["configuration"]
            variant = metadata["variant"]
            recorded_seed = saved["seed"]
            model, inputs = saved["model"], saved["input"]
            training, evaluation = saved["training"], saved["evaluation"]
            checkpoint_sha256 = metadata["checkpoint_sha256"]
            if metadata["backbone_identity"].get("regression_variant") != LATE_FUSION:
                raise ValueError(f"The checkpoint at {checkpoint} is incompatible with LLMTIE.")
        else:
            raise ValueError(f"Missing inference configuration in {metadata_path}")

        if (published is not None or seed is not None) and recorded_seed != selected_seed:
            raise ValueError(f"Requested seed {selected_seed} does not match checkpoint seed {recorded_seed}.")
        selected_seed = recorded_seed

    if type(selected_seed) is not int or not 0 <= selected_seed < 2**32:
        raise ValueError("The seed must be an integer in [0, 2**32).")
    if not isinstance(variant, str) or not variant.replace("_", "").isalnum():
        raise ValueError(f"Invalid training variant name: {variant!r}")

    modalities = tuple(model["modalities"])
    if not modalities or modalities != tuple(kind for kind in MODALITIES if kind in modalities):
        raise ValueError(f"Expected a nonempty ordered subset of {MODALITIES}, got {modalities}.")
    ordered_modalities = "|".join(modalities)
    if len(modalities) > 1:
        ordered_modalities += ";" + ",".join(modalities)
    if inference is not None and ordered_modalities != inference["args"]["llama_modality"]:
        raise ValueError("Archived LLMTIE modality order does not match the model.")
    if (inputs["current_description_copies"] != 1 or inputs["single_output_instruction"] is not True
            or inputs["prompt_padding_id"] != 0):
        raise ValueError("LLMTIE requires the Copy1 prompt, a single output instruction, and padding ID 0.")
    if evaluation["grouping"] != "per_group" or evaluation["mixed_precision"] != "fp16":
        raise ValueError("LLMTIE requires per-group evaluation in FP16.")
    vision = tuple(kind for kind in modalities if kind in ("gridsat", "tigge"))
    vit_assets = project_path(checkpoints["pretrain_vit"])
    vit_path = vit_assets if vision else None
    include_history = "textual" in modalities and inputs["include_historical_discussion"]

    return Namespace(
        root_path=PROJECT_ROOT,
        mode=mode,
        variant=variant,
        seed=selected_seed,
        test_model_path=checkpoint,
        checkpoint_sha256=checkpoint_sha256,
        output_dir=project_path(output_dir or config["output_dir"]),
        llama_path=project_path(checkpoints["base_model"]),
        vit_path=vit_path,
        llama_pretrained_gridsat_encoder=(
            vit_path / "vit-base-patch16-224-gridsat-pretrained.pth" if "gridsat" in vision else None
        ),
        llama_pretrained_tigge_encoder=(
            vit_path / "vit-base-patch16-224-tigge-pretrained.pth" if "tigge" in vision else None
        ),
        cls_stats={kind: vit_path / f"{kind}_cls_norm.json" for kind in vision},
        global_norm_path=vit_assets / "global_norm.json",
        ibtracs_path=project_path(data["observations"]),
        split_manifest=project_path(data["split_manifest"]),
        typhoon_tcd_path=project_path(data["rag_bank"]) if include_history else None,
        gridsat_dir=project_path(data["gridsat"]) if "gridsat" in modalities else None,
        tigge_dir=project_path(data["tigge"]) if "tigge" in modalities else None,
        llama_modality=ordered_modalities,
        llama_lora_r=model["language_lora_rank"],
        lora_vit_in_llama=model["vision_lora"],
        quantization_bit=model["quantization_bit"],
        exclude_current_pressure=not inputs["include_current_pressure"],
        use_role_setting_in_fusion_prompt=inputs["use_role_setting"],
        current_description_copies=inputs["current_description_copies"],
        prompt_padding_id=inputs["prompt_padding_id"],
        single_output_instruction=inputs["single_output_instruction"],
        include_historical_discussion=include_history,
        train_batch_size=training["batch_size"],
        eval_batch_size=evaluation["batch_size"],
        num_epochs=training["epochs"],
        patience=training["patience"],
        learning_rate=training["learning_rate"],
        warmup_ratio=training["warmup_ratio"],
        vis_enc_lr_scale=training["vision_lr_scale"],
        mixed_precision=evaluation["mixed_precision"],
        metadata=metadata,
        inference_config=inference,
        configuration={
            "seed": selected_seed, "model": model, "input": inputs,
            "training": training, "evaluation": evaluation,
        },
    )


def check_assets(args):
    required_paths = (
        args.ibtracs_path, args.split_manifest, args.typhoon_tcd_path,
        args.gridsat_dir, args.tigge_dir, args.llama_path, args.vit_path,
        args.llama_pretrained_gridsat_encoder, args.llama_pretrained_tigge_encoder, args.global_norm_path,
        *args.cls_stats.values(),
    )
    for path in required_paths:
        if path is not None and not path.exists():
            raise FileNotFoundError(f"Required asset not found: {path}. See the README model and data layout.")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_identity(args):
    """Bind the archived checkpoint to the same base files after moving directories."""
    args.base_model_verified = False
    args.split_manifest_sha256 = file_sha256(args.split_manifest)
    if args.metadata is None:
        return None

    if file_sha256(args.test_model_path) != args.checkpoint_sha256:
        raise ValueError(f"File does not match the archived checkpoint SHA-256: {args.test_model_path}")
    inference = args.inference_config
    if inference is None:
        if args.split_manifest_sha256 != args.metadata["split_manifest_sha256"]:
            raise ValueError("The checkpoint data split does not match the training split.")
        return args.metadata["backbone_identity"]

    assets = inference["assets"]
    if args.split_manifest_sha256 != assets["split_manifest"]["sha256"]:
        raise ValueError("The data split does not match the archived checkpoint metadata.")
    base_files = assets["mini_snapshot"]["files"]
    for name in ("model.safetensors", "added_tokens.json", "tokenizer.model", "special_tokens_map.json"):
        if name not in base_files and (args.llama_path / name).is_file():
            raise ValueError(f"Unexpected file in the published base model: {args.llama_path / name}")

    files = [(args.global_norm_path, inference["model"]["global_norm"]["sha256"])]
    for name, path in (
        ("observations", args.ibtracs_path), ("rag_bank", args.typhoon_tcd_path),
        ("gridsat_encoder", args.llama_pretrained_gridsat_encoder),
        ("tigge_encoder", args.llama_pretrained_tigge_encoder),
    ):
        if path is not None:
            files.append((path, assets[name]["sha256"]))
    files.extend((args.llama_path / name, digest) for name, digest in base_files.items())
    if args.vit_path is not None:
        files.extend((args.vit_path / name, digest) for name, digest in assets["vit"]["files"].items())
        files.extend((path, inference["model"]["cls_stats"][kind]["sha256"])
                     for kind, path in args.cls_stats.items())
    for path, expected in files:
        if file_sha256(path) != expected:
            raise ValueError(f"File does not match the archived checkpoint metadata: {path}")
    args.base_model_verified = True
    return inference["backbone_identity"]
