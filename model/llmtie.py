import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from peft import (
    LoraConfig,
    get_peft_model,
    get_peft_model_state_dict,
    prepare_model_for_kbit_training,
    set_peft_model_state_dict,
)
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    BitsAndBytesConfig,
    PreTrainedTokenizerFast,
    ViTConfig,
    ViTForImageClassification,
    ViTImageProcessor,
)


VISION_KINDS = ("gridsat", "tigge")
FEATURE_WIDTH = 128


class LoRAModule(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.lora_A = nn.Linear(in_dim, rank, bias=False)
        self.lora_B = nn.Linear(rank, out_dim, bias=False)
        self.scaling = alpha / rank
        nn.init.normal_(self.lora_A.weight, std=1 / rank)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scaling


class LinearWithLoRA(nn.Module):
    def __init__(self, linear, rank, alpha):
        super().__init__()
        self.linear = linear
        self.lora = LoRAModule(linear.in_features, linear.out_features, rank, alpha)

    def forward(self, x):
        return self.linear(x) + self.lora(x)


def inject_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            setattr(model, name, LinearWithLoRA(module, rank, alpha))
        else:
            inject_lora(module, rank, alpha)


class VisionEncoder(nn.Module):
    def __init__(self, vit_path, checkpoint_path, use_lora):
        super().__init__()
        self.config = ViTConfig.from_pretrained(vit_path, local_files_only=True)
        self.config.num_labels = 1000
        self.processor = ViTImageProcessor.from_pretrained(
            vit_path, do_rescale=False, local_files_only=True
        )
        self.vit = ViTForImageClassification(self.config)
        self.vit.initialize_weights()
        self.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=True))
        self.vit.requires_grad_(False)
        if use_lora:
            inject_lora(self.vit, rank=32, alpha=16)

    def forward(self, pixel_values):
        outputs = self.vit(
            pixel_values=pixel_values.to(next(self.vit.parameters()).device),
            output_hidden_states=True,
        )
        return outputs.hidden_states[-1][:, 0, :]


class TwoBranchWindHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.visual = nn.Sequential(nn.Linear(2 * width, FEATURE_WIDTH), nn.GELU())
        self.text = nn.Linear(width, FEATURE_WIDTH)
        self.fusion = nn.Sequential(
            nn.Linear(2 * FEATURE_WIDTH, FEATURE_WIDTH), nn.GELU(), nn.Linear(FEATURE_WIDTH, 1)
        )

    def forward(self, paired_cls, text_state):
        if paired_cls is None:
            text = self.text(text_state)
            visual = torch.zeros_like(text)
        else:
            visual = self.visual(paired_cls)
            text = self.text(text_state) if text_state is not None else torch.zeros_like(visual)
        return self.fusion(torch.cat((visual, text), dim=-1)).float()


class LLMTIE(nn.Module):
    """Encode the text and imagery separately before regressing wind speed."""

    def __init__(self, args):
        super().__init__()
        self.modality = args.llama_modality
        modalities = self.modality.partition(";")[0].split("|")
        if not set(modalities).issubset({"textual", *VISION_KINDS}) or len(set(modalities)) != len(modalities):
            raise ValueError("LLMTIE requires a nonempty subset of textual, GridSat and TIGGE.")
        self.has_text = "textual" in modalities
        self.vision_modalities = [kind for kind in VISION_KINDS if kind in modalities]
        if args.llama_lora_r < 0:
            raise ValueError("The language LoRA rank must be nonnegative.")

        source_path = Path(args.llama_path)
        source = str(source_path)
        checkpoint_source = (
            source_path.relative_to(args.root_path) if source_path.is_relative_to(args.root_path) else source_path
        )
        if self.has_text:
            backbone = self._load_language_backbone(args, source)
            config = backbone.config
        else:
            config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        revision = getattr(config, "_commit_hash", None)
        self.llama_tokenizer = PreTrainedTokenizerFast.from_pretrained(
            source, revision=revision, padding_side="right", local_files_only=True
        )
        if self.llama_tokenizer.pad_token_id is None:
            raise ValueError("The MiniCPM5 tokenizer must define a padding token.")

        self.backbone_identity = {
            "source": checkpoint_source.as_posix(),
            "revision": revision,
            "model_type": config.model_type if self.has_text else "vision_only",
            "hidden_size": config.hidden_size,
            "lora_rank": args.llama_lora_r if self.has_text else 0,
            "modality": self.modality,
            "vision_lora": args.lora_vit_in_llama,
            "vision_token_ids": {},
            "regression_variant": "two_branch_late_fusion",
            "prompt_modality": "textual" if self.has_text else None,
            "visual_feature_width": FEATURE_WIDTH,
            "text_feature_width": FEATURE_WIDTH,
        }
        if self.has_text:
            required_rows = len(self.llama_tokenizer)
            if required_rows > backbone.get_input_embeddings().num_embeddings:
                backbone.resize_token_embeddings(required_rows, mean_resizing=False)
            self.backbone_identity.update(
                num_hidden_layers=config.num_hidden_layers,
                vocab_size=config.vocab_size,
                quantization_bit=args.quantization_bit,
            )
            self.llama_model = self._prepare_language_backbone(backbone, args.llama_lora_r)

        for kind in self.vision_modalities:
            encoder = VisionEncoder(
                args.vit_path,
                getattr(args, f"llama_pretrained_{kind}_encoder"),
                args.lora_vit_in_llama,
            )
            setattr(self, f"{kind}_encoder", encoder)
            setattr(self, f"{kind}_projector", nn.Linear(encoder.config.hidden_size, config.hidden_size))

        # The archived constructor drew a linear head first when text was active.
        # Its replacement draws from that same RNG state without advancing it for the data loaders.
        if self.has_text:
            self.typhoon_prediction_head = nn.Linear(config.hidden_size, 1)
        with torch.random.fork_rng(devices=[]):
            self.typhoon_prediction_head = TwoBranchWindHead(config.hidden_size)

    @staticmethod
    def _load_language_backbone(args, source):
        if args.quantization_bit == 4:
            quantization = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
        elif args.quantization_bit == 8:
            quantization = BitsAndBytesConfig(load_in_8bit=True)
        else:
            raise ValueError("LLMTIE supports 4-bit and 8-bit quantization.")

        return AutoModel.from_pretrained(
            source,
            dtype="auto",
            quantization_config=quantization,
            device_map={"": torch.device(args.device)},
            trust_remote_code=False,
            local_files_only=True,
        )

    @staticmethod
    def _prepare_language_backbone(backbone, rank):
        backbone = prepare_model_for_kbit_training(
            backbone, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if rank > 0:
            backbone = get_peft_model(
                backbone,
                LoraConfig(
                    r=rank,
                    bias="none",
                    task_type="FEATURE_EXTRACTION",
                    target_modules=["q_proj", "v_proj"],
                    lora_dropout=0.05,
                    lora_alpha=16,
                ),
            )
        return backbone

    @property
    def llmtie_worker_image_processors(self):
        return {kind: getattr(self, f"{kind}_encoder").processor for kind in self.vision_modalities}

    def forward(self, inputs):
        head = self.typhoon_prediction_head
        text_state = None
        if self.has_text:
            mask = inputs["prompt_mask"]
            outputs = self.llama_model(
                input_ids=inputs["prompt_ids"], attention_mask=mask,
                output_hidden_states=False, use_cache=False, return_dict=True,
            )
            rows = torch.arange(mask.shape[0], device=mask.device)
            text_state = outputs.last_hidden_state[rows, mask.sum(dim=1) - 1].to(dtype=head.text.weight.dtype)

        projected = {}
        for kind in self.vision_modalities:
            encoder = getattr(self, f"{kind}_encoder")
            projector = getattr(self, f"{kind}_projector")
            projected[kind] = projector(encoder(inputs[f"{kind}_pixel_values"]))
        paired_cls = None
        if projected:
            active = next(iter(projected.values()))
            paired_cls = torch.cat([
                projected[kind] if kind in projected else torch.zeros_like(active) for kind in VISION_KINDS
            ], dim=-1)
        return head(paired_cls, text_state)


def _standardize_cls(projector, inputs):
    (cls,) = inputs
    return ((cls.float() - projector.cls_mean) / projector.cls_std,)


@torch.no_grad()
def configure_model(model, args, train_samples, *, expected_identity=None):
    """Install the fixed training-set CLS statistics on the selected projectors."""
    identity = dict(model.backbone_identity)
    if args.global_norm_path is not None:
        payload = Path(args.global_norm_path).read_bytes()
        identity["visual_input_scaling"] = {
            "method": "train_global_minmax_clip_v1",
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    encoder_digests = {}
    for kind in model.vision_modalities:
        encoder_path = getattr(args, f"llama_pretrained_{kind}_encoder")
        with Path(encoder_path).open("rb") as stream:
            encoder_digests[kind] = hashlib.file_digest(stream, "sha256").hexdigest()

        stats_path = Path(args.cls_stats[kind])
        payload = stats_path.read_bytes()
        stats = json.loads(payload)
        method = stats["method"]
        if method != "fixed_train_per_dimension_zscore" or stats["observations"] != train_samples:
            raise ValueError(f"CLS statistics do not match the training split or method: {stats_path}")

        projector = getattr(model, f"{kind}_projector")
        device = projector.weight.device
        mean = torch.tensor(stats["mean"], dtype=torch.float32, device=device)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=device)
        if mean.shape != (projector.in_features,) or std.shape != mean.shape:
            raise ValueError(f"CLS statistics have the wrong dimension: {stats_path}")
        if not (torch.isfinite(mean).all() and torch.isfinite(std).all() and (std > 0).all()):
            raise ValueError(f"CLS statistics require finite means and positive deviations: {stats_path}")

        if args.mode == "train":
            # Preserve the initial projection in the standardized coordinates.
            projector.bias.add_(projector.weight @ mean)
            projector.weight.mul_(std.unsqueeze(0))
        projector.register_buffer("cls_mean", mean, persistent=False)
        projector.register_buffer("cls_std", std, persistent=False)
        projector.register_forward_pre_hook(_standardize_cls)
        identity[f"{kind}_cls_norm"] = {
            "method": method,
            "stats_sha256": hashlib.sha256(payload).hexdigest(),
        }
    identity["fusion_encoder_sha256"] = encoder_digests

    if expected_identity is not None:
        if args.base_model_verified:
            # Match the recorded source only after verifying the local snapshot files.
            identity.update(source=expected_identity["source"], revision=expected_identity["revision"])
        if identity != expected_identity:
            mismatches = sorted(
                key for key in identity.keys() | expected_identity.keys()
                if identity.get(key) != expected_identity.get(key) or key not in identity or key not in expected_identity
            )
            raise ValueError(f"LLMTIE checkpoint backbone identity differs for {', '.join(mismatches)}.")
    model.backbone_identity = identity


def _adapter_state(model):
    return get_peft_model_state_dict(
        model.llama_model,
        adapter_name=model.llama_model.active_adapter,
        save_embedding_layers=False,
    )


def _checkpoint_groups(model):
    trainable = {name: value for name, value in model.named_parameters() if value.requires_grad}
    return {
        "gridsat_enc": {name: value for name, value in trainable.items() if name.startswith("gridsat_")},
        "tigge_enc": {name: value for name, value in trainable.items() if name.startswith("tigge_")},
        "prediction_head": {
            f"typhoon_prediction_head.{name}": value
            for name, value in model.typhoon_prediction_head.state_dict().items()
        },
    }


def save_checkpoint(model, optimizer, epoch, eval_loss, eval_min_loss, filepath):
    """Save the trainable weights in the original LLMTIE checkpoint format."""
    destination = Path(filepath)
    checkpoint = {
        **_checkpoint_groups(model),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "eval_loss": eval_loss,
        "eval_min_loss": eval_min_loss,
        "llmtie_fast_image_processor": False,
        "backbone_identity": model.backbone_identity,
    }
    if model.backbone_identity["lora_rank"] > 0:
        checkpoint["llama_adapter"] = _adapter_state(model)
    stream = NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False)
    temporary_path = Path(stream.name)
    try:
        with stream:
            torch.save(checkpoint, stream)
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _check_state(state, expected, group, checkpoint_path):
    if not isinstance(state, dict) or state.keys() != expected.keys() or any(
        not torch.is_tensor(state[key]) or state[key].shape != value.shape
        for key, value in expected.items()
    ):
        raise ValueError(f"Checkpoint {group} weights do not match LLMTIE: {checkpoint_path}")


def load_checkpoint(model, checkpoint_path, accelerator):
    """Load the trained parameters into the already constructed local model."""
    unwrapped = accelerator.unwrap_model(model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("backbone_identity") != unwrapped.backbone_identity:
        raise ValueError(f"LLMTIE backbone identity mismatch: {checkpoint_path}")
    if checkpoint.get("llmtie_fast_image_processor", False) is not False:
        raise ValueError(f"LLMTIE checkpoint must use the slow image processor: {checkpoint_path}")

    states = {}
    for group, expected in _checkpoint_groups(unwrapped).items():
        state = checkpoint.get(group)
        _check_state(state, expected, group, checkpoint_path)
        states.update(state)
    if unwrapped.backbone_identity["lora_rank"] > 0:
        adapter = checkpoint.get("llama_adapter")
        _check_state(adapter, _adapter_state(unwrapped), "language LoRA", checkpoint_path)
        set_peft_model_state_dict(
            unwrapped.llama_model, adapter, adapter_name=unwrapped.llama_model.active_adapter
        )

    unwrapped.load_state_dict(states, strict=False)
    return model
