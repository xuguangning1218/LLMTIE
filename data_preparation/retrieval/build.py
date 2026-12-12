"""Encode a paired historical archive or attach top-1 retrievals to observations."""

import argparse
import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from .pair_history import read_ir


DEFAULT_VIT_CONFIG = Path(__file__).with_name("vit")
DEFAULT_SPLIT = Path("data/splits/cyclone_seed42.json")
MATCH_COLUMN = "MATCHING_RAG_ITEMS"
HIT_COLUMN = "RAG_HIT_COUNT"
MISSING_MATCH = -1
EMBEDDING_DIM = 768


class ImageKey(NamedTuple):
    sid: str
    time: datetime
    name: str

    def relative_path(self):
        return Path(self.sid) / self.name


class CaseKey(NamedTuple):
    record_id: int
    image: ImageKey
    available_at: datetime


def _filename(path):
    return PurePosixPath(str(path).replace("\\", "/")).name


def _image_key(sid, timestamp, path):
    name = _filename(path)
    if not re.fullmatch(r"[0-9]{7}[NS][0-9]{5}", sid) or name != f"{sid}.{timestamp:%Y%m%d%H%M}.npy":
        raise ValueError(f"Image filename {name!r} differs from its SID or observation time")
    return ImageKey(sid, timestamp, name)


def _utc_timestamp(value):
    timestamp = datetime.fromisoformat(value)
    if timestamp.tzinfo is not None:
        timestamp = timestamp.astimezone(UTC).replace(tzinfo=None)
    return timestamp


def _read_manifest(path):
    with path.open(encoding="utf-8") as file:
        manifest = json.load(file)
    if manifest.get("schema_version") != 1 or manifest.get("split_unit") != "cyclone":
        raise ValueError("Unsupported cyclone split manifest")
    return manifest


def _read_archive(path, manifest):
    records = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(records, (list, tuple)) or not records:
        raise ValueError("A paired archive must contain historical discussion records")
    records = sorted(records, key=lambda record: int(record["id"]))
    ids = set()
    groups = set()
    cases = []
    test_sids = set(manifest["sids"]["test"])
    first_year, last_year = manifest["years"]["train"]
    for record in records:
        record_id = int(record["id"])
        sid = record["source_sid"]
        if record_id < 1 or record_id in ids:
            raise ValueError(f"Invalid or repeated archive ID {record_id}")
        ids.add(record_id)
        valid_time = _utc_timestamp(record["discussion_valid_time"])
        image_time = _utc_timestamp(record["match_record_time"])
        if (
            sid in test_sids
            or not first_year <= valid_time.year <= last_year
            or not first_year <= image_time.year <= last_year
        ):
            raise ValueError(f"Case {record_id} is outside the historical archive cohort")
        path = PurePosixPath(str(record["match_satelite_img_path"]).replace("\\", "/"))
        image = _image_key(sid, image_time, path)
        if path.parent.name != sid:
            raise ValueError(f"Case {record_id} does not pair with its own cyclone's image directory")
        issued = _utc_timestamp(record["discussion_issued_at"])
        listed = _utc_timestamp(record["raw_listed_at"])
        available = _utc_timestamp(record["available_at"])
        if available != max(issued, listed, image_time):
            raise ValueError(f"Case {record_id} has inconsistent availability time")
        digest = record["source_text_sha256"]
        group = (sid, valid_time, digest)
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None or group in groups:
            raise ValueError(f"Invalid or repeated discussion source for case {record_id}")
        groups.add(group)
        if not isinstance(record["llama_summary"], str) or not record["llama_summary"].strip():
            raise ValueError(f"Case {record_id} has no discussion summary")
        cases.append(CaseKey(record_id, image, available))
    return records, cases


def _read_observations(path, manifest):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        columns = reader.fieldnames or []
        required = {"SID", "YEAR", "MONTH", "DAY", "HOUR", "PATH", "WIND_SPEED"}
        if not required.issubset(columns):
            raise ValueError(f"Missing observation columns {sorted(required - set(columns))}")
        rows = list(reader)

    expected = dict(zip(manifest["sample_keys"], manifest["sample_targets"], strict=True))
    queries = []
    seen = set()
    for row in rows:
        sid = row["SID"]
        hour, minute = divmod(int(row["HOUR"]), 100)
        timestamp = datetime(int(row["YEAR"]), int(row["MONTH"]), int(row["DAY"]), hour, minute)
        key = f"{sid}|{timestamp:%Y-%m-%dT%H:%M:%S}"
        if key in seen or key not in expected or float(row["WIND_SPEED"]) != expected[key]:
            raise ValueError(f"Observation or wind-speed label differs from the cyclone split manifest: {key}")
        seen.add(key)
        queries.append(_image_key(sid, timestamp, row["PATH"]))
    if seen != expected.keys():
        raise ValueError("Observation CSV does not cover the complete cyclone split manifest")
    return columns, rows, queries


def _image_tensor(path):
    ir, valid, rejection = read_ir(path)
    if rejection is not None:
        raise ValueError(f"GridSat retrieval image failed quality checks ({rejection}): {path}")
    if not valid.all():
        ir = np.where(valid, ir, np.median(ir[valid]))
    minimum, maximum = ir.min(), ir.max()
    normalized = np.ascontiguousarray((ir - minimum) / (maximum - minimum))
    return torch.from_numpy(normalized).repeat(3, 1, 1)


def _load_encoder(encoder_path, config_path, device):
    import transformers

    config = transformers.ViTConfig.from_pretrained(config_path, local_files_only=True)
    config.num_labels = 1000
    model = transformers.ViTForImageClassification(config)
    state = torch.load(encoder_path, map_location="cpu", weights_only=True)
    model.load_state_dict({name.removeprefix("vit."): value for name, value in state.items()}, strict=True)
    slow_processor = getattr(transformers, "ViTImageProcessorPil", transformers.ViTImageProcessor)
    processor = slow_processor.from_pretrained(config_path, do_rescale=False, local_files_only=True)
    return model.vit.to(device).eval().requires_grad_(False), processor


@torch.inference_mode()
def _encode_batch(model, processor, images, device):
    pixels = processor(images=images, return_tensors="pt")["pixel_values"].to(device)
    vectors = model(pixel_values=pixels).last_hidden_state[:, 0, :]
    if not torch.isfinite(vectors).all():
        raise ValueError("The GridSat retrieval encoder produced invalid embeddings")
    return vectors


def _batches(image_keys, image_root, batch_size):
    for start in range(0, len(image_keys), batch_size):
        keys = image_keys[start:start + batch_size]
        yield keys, [_image_tensor(image_root / key.relative_path()) for key in keys]


def _gallery_vectors(records, device):
    vectors = []
    for record in records:
        vector = record.get("gridsat_embedding")
        if (
            not isinstance(vector, torch.Tensor)
            or vector.shape != (EMBEDDING_DIM,)
            or vector.dtype != torch.float32
            or not torch.isfinite(vector).all()
        ):
            raise ValueError(f"Case {record['id']} has no valid float32 retrieval embedding. Build the archive first.")
        vectors.append(vector)
    return torch.stack(vectors).to(device)


def _top_matches(query_vectors, queries, gallery, cases):
    scores = F.normalize(query_vectors, dim=1) @ F.normalize(gallery, dim=1).T
    # The gallery is sorted by record ID, and a stable sort keeps that order on ties.
    rankings = torch.argsort(scores, descending=True, stable=True, dim=1).cpu().tolist()
    matches = []
    for query, ranking in zip(queries, rankings, strict=True):
        for index in ranking:
            case = cases[index]
            image = case.image
            if case.available_at >= query.time or image.name == query.name:
                continue
            if image.sid == query.sid and image.time == query.time:
                continue
            matches.append(case.record_id)
            break
        else:
            matches.append(MISSING_MATCH)
    return matches


def _build_archive(args, manifest):
    records, cases = _read_archive(args.source_archive, manifest)
    model, processor = _load_encoder(args.encoder, args.vit_config, args.device)
    offset = 0
    for keys, images in _batches([case.image for case in cases], args.image_root, args.batch_size):
        vectors = _encode_batch(model, processor, images, args.device).cpu()
        batch_records = records[offset:offset + len(keys)]
        for record, image, vector in zip(batch_records, keys, vectors, strict=True):
            record["match_satelite_img_path"] = image.relative_path().as_posix()
            record["gridsat_embedding"] = vector
        offset += len(keys)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as file:
        torch.save(records, file)
    print(f"Encoded {len(records)} historical cases to {args.output}")


def _write_ranked_csv(path, columns, rows, matches):
    columns = columns + [name for name in (MATCH_COLUMN, HIT_COLUMN) if name not in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for row, match in zip(rows, matches, strict=True):
            row[MATCH_COLUMN] = match
            row[HIT_COLUMN] = int(match != MISSING_MATCH)
            writer.writerow(row)


def _rank_observations(args, manifest):
    columns, rows, queries = _read_observations(args.observations, manifest)
    records, cases = _read_archive(args.archive, manifest)
    gallery = _gallery_vectors(records, args.device)
    model, processor = _load_encoder(args.encoder, args.vit_config, args.device)
    matches = []
    for keys, images in _batches(queries, args.image_root, args.batch_size):
        vectors = _encode_batch(model, processor, images, args.device)
        matches.extend(_top_matches(vectors, keys, gallery, cases))
    _write_ranked_csv(args.output, columns, rows, matches)
    hits = sum(match != MISSING_MATCH for match in matches)
    print(f"Ranked {len(queries)} observations with {hits} historical matches. Wrote {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--image-root", type=Path, required=True, help="GridSat NumPy folder with one directory per SID")
    common.add_argument("--encoder", type=Path, required=True, help="Exported GridSat retrieval ViT weights")
    common.add_argument("--vit-config", type=Path, default=DEFAULT_VIT_CONFIG, help="Frozen retrieval config and processor directory")
    common.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    common.add_argument("--batch-size", type=int, default=32)
    common.add_argument("--device", default="cuda")
    common.add_argument("--output", type=Path, required=True, help="Path for a new output file")
    commands = parser.add_subparsers(dest="command", required=True)
    archive = commands.add_parser("archive", parents=[common], help="Encode images for frozen historical pairings")
    archive.add_argument("--source-archive", type=Path, required=True, help="Paired records with discussion summaries")
    archive.set_defaults(run=_build_archive)
    rank = commands.add_parser("rank", parents=[common], help="Rank the archive and attach top-1 IDs to the observations")
    rank.add_argument("--archive", type=Path, required=True, help="Historical archive with retrieval embeddings")
    rank.add_argument("--observations", type=Path, required=True, help="The full observation CSV for the split")
    rank.set_defaults(run=_rank_observations)
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.device = torch.device(args.device)
    args.run(args, _read_manifest(args.split_manifest))


if __name__ == "__main__":
    main()
