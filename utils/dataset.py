"""Frozen RAG inputs and cyclone-disjoint loaders for LLMTIE."""

import hashlib
import json
import re
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


_SPLITS = ("train", "validation", "test")
_TIME_COLUMNS = ("YEAR", "MONTH", "DAY", "HOUR")
_GRID_PATH_PREFIX = ("data", "GridSat_B1_new_TIGGE_npy")
_CHANNELS = {"gridsat": 1, "tigge": 3}
_GLOBAL_NORM_METHOD = "train_global_minmax_clip_v1"
_TEXT_PROMPT = " the textual embedding:\n----\n{text}\n----\n"
_OUTPUT_PROMPT = "Provide an estimation of the cyclone's intensity."
_RAG_INTRO = "The following forecaster discussion from a historically analogous tropical cyclone is provided as a reference."


def _integer_column(frame, column):
    values = pd.to_numeric(frame[column], errors="raise")
    if not np.isfinite(values).all() or (values % 1 != 0).any():
        raise ValueError(f"{column} must contain finite integers")
    return values.astype("int64")


def _sample_keys(frame):
    year, month, day, hour_minute = (_integer_column(frame, name) for name in _TIME_COLUMNS)
    if (hour_minute < 0).any() or (hour_minute // 100 > 23).any() or (hour_minute % 100 > 59).any():
        raise ValueError("HOUR must contain valid HHMM times")
    timestamps = pd.to_datetime(
        {"year": year, "month": month, "day": day, "hour": hour_minute // 100, "minute": hour_minute % 100},
        utc=True,
        errors="raise",
    )
    keys = (frame["SID"].astype(str) + "|" + timestamps.dt.strftime("%Y-%m-%dT%H:%M:%S")).tolist()
    if len(set(keys)) != len(keys):
        raise ValueError("Dataset has duplicate SID/timestamp keys")
    return keys


def _fingerprint(values):
    encoded = json.dumps(sorted(values), ensure_ascii=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_splits(csv_path, manifest_path, *, use_text=True):
    frame = pd.read_csv(csv_path)
    required = {"SID", "BASIN", "PATH", "WIND_SPEED", "SIMPSON_CLASSIFICATION", *_TIME_COLUMNS}
    if use_text:
        required.update(("expert_text", "MATCHING_RAG_ITEMS", "RAG_HIT_COUNT"))
    if not required.issubset(frame.columns):
        raise ValueError(f"Observation CSV is missing columns {sorted(required - set(frame.columns))}")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("split_unit") != "cyclone":
        raise ValueError("Unsupported split manifest schema or split unit")
    train_years, test_years = (tuple(manifest["years"][name]) for name in ("train", "test"))
    for interval in (train_years, test_years):
        if len(interval) != 2 or interval[0] > interval[1]:
            raise ValueError("Split year ranges must contain an ordered start and end")
    if max(train_years[0], test_years[0]) <= min(train_years[1], test_years[1]):
        raise ValueError("Training and test year ranges must not overlap")

    sid_sets = {}
    for name in _SPLITS:
        values = manifest["sids"][name]
        if not isinstance(values, list) or any(not isinstance(sid, str) for sid in values):
            raise ValueError(f"Manifest {name} SIDs must be a list of strings")
        sid_sets[name] = set(values)
        if len(sid_sets[name]) != len(values):
            raise ValueError(f"Manifest {name} contains duplicate SIDs")
    all_sids = set.union(*sid_sets.values())
    if len(all_sids) != sum(len(sids) for sids in sid_sets.values()):
        raise ValueError("Manifest SID assignments are not disjoint")

    saved_keys = manifest["sample_keys"]
    if (
        not isinstance(saved_keys, list)
        or any(not isinstance(key, str) for key in saved_keys)
        or len(set(saved_keys)) != len(saved_keys)
        or manifest.get("source_sample_count") != len(saved_keys)
        or manifest.get("source_fingerprint") != _fingerprint(saved_keys)
    ):
        raise ValueError("Manifest sample keys or fingerprint are invalid")
    saved_targets = manifest["sample_targets"]
    if (
        not isinstance(saved_targets, list)
        or len(saved_targets) != len(saved_keys)
        or any(not isinstance(value, (int, float)) or isinstance(value, bool) for value in saved_targets)
        or not np.isfinite(saved_targets).all()
        or manifest.get("targets_fingerprint") != _fingerprint(list(zip(saved_keys, saved_targets)))
    ):
        raise ValueError("Manifest target binding is missing or invalid")

    represented_sids = set()
    training_sids = sid_sets["train"] | sid_sets["validation"]
    for key in saved_keys:
        sid, separator, timestamp = key.partition("|")
        if not separator:
            raise ValueError("Manifest sample key has no timestamp")
        parsed = datetime.fromisoformat(timestamp)
        if timestamp != parsed.strftime("%Y-%m-%dT%H:%M:%S"):
            raise ValueError("Manifest sample timestamp is not canonical")
        if test_years[0] <= parsed.year <= test_years[1]:
            eligible_sids = sid_sets["test"]
        elif train_years[0] <= parsed.year <= train_years[1]:
            eligible_sids = training_sids
        else:
            raise ValueError("Manifest sample is outside its declared year ranges")
        if sid not in eligible_sids:
            raise ValueError("Manifest sample disagrees with its SID/year assignment")
        represented_sids.add(sid)
    if represented_sids != all_sids:
        raise ValueError("Manifest contains SIDs without samples")

    sids = frame["SID"].astype("string").str.strip()
    if sids.isna().any() or sids.eq("").any() or sids.str.contains("|", regex=False).any():
        raise ValueError("SID must be nonempty and cannot contain '|'")
    years = _integer_column(frame, "YEAR")
    included = years.between(*train_years) | years.between(*test_years)
    frame = frame.loc[included].assign(SID=sids.loc[included].astype(str), YEAR=years.loc[included])
    keys = _sample_keys(frame)
    if set(keys) != set(saved_keys):
        raise ValueError("Observation keys do not match the complete split manifest")
    targets = pd.to_numeric(frame["WIND_SPEED"], errors="raise").to_numpy(dtype="float64")
    expected_targets = dict(zip(saved_keys, saved_targets))
    if any(value != expected_targets[key] for key, value in zip(keys, targets)):
        raise ValueError("Dataset WIND_SPEED targets differ from the split manifest")
    frame = frame.iloc[sorted(range(len(keys)), key=keys.__getitem__)]
    return {
        name: frame[frame["SID"].isin(sid_sets[name])].reset_index(drop=True)
        for name in _SPLITS
    }, test_years


def _load_summaries(path):
    records = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError("The RAG bank must contain historical discussions")
    summaries = {}
    for record in records:
        record_id, summary = int(record["id"]), record.get("llama_summary")
        if record_id < 1 or record_id in summaries or not isinstance(summary, str) or not summary.strip():
            raise ValueError(f"Invalid or duplicate historical discussion ID {record_id}")
        summaries[record_id] = summary
    return summaries


def _top_match(value, count):
    value, count = str(value), str(count)
    if value == "-1" and count == "0":
        return None
    if count != "1" or re.fullmatch(r"[1-9][0-9]*", value) is None:
        raise ValueError(f"Invalid RAG top-1 reference {value!r} with hit count {count!r}")
    return int(value)


def _build_prompt(description, summary, *, use_role):
    parts = [description]
    if summary is not None:
        parts.extend((_RAG_INTRO, f"No. 1:\n{summary}"))
    prefix = "Assuming you are an professional typhoon expert, please observe" if use_role else "Please observe"
    prompt = prefix + _TEXT_PROMPT.format(text="\n".join(parts)) + _OUTPUT_PROMPT + "\n"
    if "<gridsat>" in prompt or "<tigge>" in prompt:
        raise ValueError("The MiniCPM text prompt contains a reserved visual placeholder")
    return prompt


def _file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_global_bounds(path, observations_path, split_path, train_samples, *, expected_sha256=None):
    """Bind train-only scaling to the same observations and SID split as the run."""
    payload = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError(f"Global normalization SHA-256 mismatch: {path}")
    record = json.loads(payload)
    if not isinstance(record, dict) or record.get("method") != _GLOBAL_NORM_METHOD:
        raise ValueError(f"Invalid LateFusion global normalization method: {path}")
    fit = record.get("fit")
    if (not isinstance(fit, dict) or fit.get("split_manifest_sha256") != _file_sha256(split_path)
            or fit.get("observations_sha256") != _file_sha256(observations_path)
            or fit.get("samples") != train_samples):
        raise ValueError("Global normalization statistics do not match this training cohort")
    recorded_bounds = record.get("bounds")
    if not isinstance(recorded_bounds, dict) or recorded_bounds.keys() != _CHANNELS.keys():
        raise ValueError("LateFusion global normalization requires bounds for GridSat and TIGGE")
    bounds = {}
    for kind, channels in _CHANNELS.items():
        values = np.asarray(recorded_bounds[kind], dtype=np.float64)
        if values.shape != (2, channels) or not np.isfinite(values).all() or not (values[1] > values[0]).all():
            raise ValueError(f"Invalid global min/max for {kind}: {path}")
        bounds[kind] = tuple(values)
    return bounds


def _scaled_field(path, kind, bounds):
    raw = np.load(path, allow_pickle=False)
    if raw.ndim != 3 or 0 in raw.shape or raw.dtype.kind not in "fiu":
        raise ValueError(f"Invalid channel-first {kind} array shape {raw.shape}: {path}")
    if kind == "gridsat":
        raw = raw[:1]
    if raw.shape[0] != _CHANNELS[kind]:
        raise ValueError(f"Invalid channel-first {kind} array shape {raw.shape}: {path}")
    if not np.isfinite(raw).all():
        raise ValueError(f"Nonfinite values in {kind} input: {path}")
    if kind == "gridsat" and (raw < 0).any():
        raise ValueError(f"Negative infrared brightness temperature (GridSat missing value): {path}")
    low, high = bounds[kind]
    scaled = (raw - low[:, None, None]) / (high - low)[:, None, None]
    image = torch.from_numpy(np.clip(scaled, 0, 1).astype(np.float32))
    return image.repeat(3, 1, 1) if kind == "gridsat" else image


def _relative_image_path(path):
    parts = PurePosixPath(path).parts
    if parts[:2] != _GRID_PATH_PREFIX or len(parts) <= 2 or ".." in parts:
        raise ValueError(f"Unexpected observation image path {path!r}")
    return Path(*parts[2:])


class _LLMTIEDataset(Dataset):
    def __init__(self, frame, args, tokenizer, summaries, visual_modalities, bounds):
        self.df = frame
        self.tokenizer = tokenizer
        self.summaries = summaries
        self.has_text = "textual" in args.llama_modality.partition(";")[0].split("|")
        self.include_history = args.include_historical_discussion and summaries is not None
        self.exclude_current_pressure = args.exclude_current_pressure
        self.use_role = args.use_role_setting_in_fusion_prompt
        self.empty_prompt = torch.empty(0, dtype=torch.long)
        self.bounds = bounds
        self.image_dirs = {
            kind: Path(args.root_path) / getattr(args, f"{kind}_dir") for kind in visual_modalities
        }

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        prompt_ids = prompt_mask = self.empty_prompt
        if self.has_text:
            prompt = self._prompt(row)
            tokens = self.tokenizer(prompt, return_tensors="pt", padding="longest")
            prompt_ids, prompt_mask = tokens.input_ids.squeeze(0), tokens.attention_mask.squeeze(0)
        inputs = {"prompt_ids": prompt_ids, "prompt_mask": prompt_mask}
        if self.image_dirs:
            relative = _relative_image_path(row["PATH"])
            for kind, directory in self.image_dirs.items():
                inputs[kind] = _scaled_field(directory / relative, kind, self.bounds)
        return inputs, torch.tensor([float(row["WIND_SPEED"])], dtype=torch.float32)

    def _prompt(self, row):
        description = row["expert_text"]
        if self.exclude_current_pressure:
            description, count = re.subn(
                r"\s+with\s+[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:hpa|mbar|mb)\b(?=\s+located\b)",
                "", description, count=1, flags=re.IGNORECASE,
            )
            if count != 1:
                raise ValueError("Cannot exclude current pressure from the current description")
        summary = None
        if self.include_history:
            discussion = _top_match(row["MATCHING_RAG_ITEMS"], row["RAG_HIT_COUNT"])
            if discussion is not None:
                summary = self.summaries[discussion]
        return _build_prompt(description, summary, use_role=self.use_role)


class _ImageCollator:
    def __init__(self, image_processors, visual_modalities, prompt_padding_id):
        if set(image_processors) != set(visual_modalities):
            raise ValueError("The slow ViT image processors must match the active vision modalities")
        self.image_processors = {kind: image_processors[kind] for kind in visual_modalities}
        self.prompt_padding_id = prompt_padding_id

    def __call__(self, batch):
        samples, targets = zip(*batch)
        inputs = {
            "prompt_ids": pad_sequence(
                [sample["prompt_ids"] for sample in samples], batch_first=True, padding_value=self.prompt_padding_id,
            ),
            "prompt_mask": pad_sequence([sample["prompt_mask"] for sample in samples], batch_first=True, padding_value=0),
        }
        for kind, processor in self.image_processors.items():
            images = torch.stack([sample[kind] for sample in samples])
            inputs[f"{kind}_pixel_values"] = processor(images=images, return_tensors="pt")["pixel_values"]
        return inputs, torch.stack(targets)


class DataLoaderBuilder:
    """Read frozen observations and construct the LLMTIE loaders."""

    def __init__(self, args):
        self.args = args
        root = Path(args.root_path)
        modalities = args.llama_modality.partition(";")[0].split("|")
        if len(modalities) != len(set(modalities)) or not set(modalities).issubset({"textual", *_CHANNELS}):
            raise ValueError(f"Unsupported modality combination {args.llama_modality!r}")
        self.visual_modalities = tuple(kind for kind in _CHANNELS if kind in modalities)
        self.has_text = "textual" in modalities
        config = args.inference_config or {}
        if self.has_text and (args.current_description_copies != 1 or not args.single_output_instruction):
            raise ValueError("LateFusion requires one current description and one output instruction")
        observations_path, split_path = root / args.ibtracs_path, root / args.split_manifest
        self.splits, self.test_years = _load_splits(observations_path, split_path, use_text=self.has_text)
        self.train_samples = len(self.splits["train"])
        self.summaries = None
        if self.has_text and args.include_historical_discussion:
            if args.typhoon_tcd_path is None:
                raise ValueError("LateFusion historical discussions require a RAG bank")
            self.summaries = _load_summaries(root / args.typhoon_tcd_path)
        self._check_splits(config.get("splits", {}))
        if self.visual_modalities and args.global_norm_path is None:
            raise ValueError("LateFusion visual inputs require global normalization statistics")
        self.bounds = None
        if args.global_norm_path is not None:
            expected = config.get("model", {}).get("global_norm", {}).get("sha256")
            self.bounds = _read_global_bounds(
                root / args.global_norm_path, observations_path, split_path, self.train_samples,
                expected_sha256=expected,
            )

    def _check_splits(self, recorded_splits):
        for name, frame in self.splits.items():
            expected = recorded_splits.get(name, {})
            if "samples" in expected and expected["samples"] != len(frame):
                raise ValueError(f"The {name} split sample count differs from the checkpoint")
            if "ordered_keys_sha256" in expected:
                keys = json.dumps(_sample_keys(frame), separators=(",", ":")).encode("utf-8")
                if hashlib.sha256(keys).hexdigest() != expected["ordered_keys_sha256"]:
                    raise ValueError(f"The {name} split observation order differs from the checkpoint")
            if not self.has_text:
                continue
            hits = 0
            for description, match, count in zip(
                frame["expert_text"], frame["MATCHING_RAG_ITEMS"], frame["RAG_HIT_COUNT"], strict=True,
            ):
                if not isinstance(description, str) or not description.strip():
                    raise ValueError(f"The {name} split contains an empty current description")
                discussion = _top_match(match, count)
                if discussion is not None:
                    if self.summaries is not None and discussion not in self.summaries:
                        raise ValueError(f"The {name} split references missing discussion ID {discussion}")
                    hits += 1
            if ("hits" in expected and expected["hits"] != hits
                    or "misses" in expected and expected["misses"] != len(frame) - hits):
                raise ValueError(f"The {name} split RAG hit/miss counts differ from the checkpoint")

    def build(self, tokenizer, image_processors):
        args = self.args
        collate = _ImageCollator(image_processors, self.visual_modalities, args.prompt_padding_id)
        training_mode = args.mode == "train"

        def loader(frame, *, training=False):
            if frame.empty:
                return None
            # LateFusion uses the global Torch RNG for training and checkpoint replay.
            return DataLoader(
                _LLMTIEDataset(frame, args, tokenizer, self.summaries, self.visual_modalities, self.bounds),
                batch_size=args.train_batch_size if training else args.eval_batch_size,
                shuffle=training,
                num_workers=4,
                pin_memory=True,
                drop_last=training,
                collate_fn=collate,
            )

        loaders = {}
        if training_mode:
            loaders["train"] = loader(self.splits["train"], training=True)
        loaders["val"] = loader(self.splits["validation"])
        test = self.splits["test"]
        for year in range(self.test_years[0], self.test_years[1] + 1):
            stream = f"test_{year}"
            loaders[stream] = loader(test.loc[test["YEAR"].eq(year)].reset_index(drop=True))
        for category in test["SIMPSON_CLASSIFICATION"].dropna().unique():
            stream = f"test_simpson_{category}"
            loaders[stream] = loader(test.loc[test["SIMPSON_CLASSIFICATION"].eq(category)].reset_index(drop=True))
        loaders["test_all"] = loader(test)
        return loaders
