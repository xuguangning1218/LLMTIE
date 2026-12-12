"""Pair historical NHC discussions to the closest usable GridSat imagery."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pandas as pd

ATCF_RE = re.compile(r"\b(?:AL|EP|CP)\d{6}\b", re.I)
INIT_RE = re.compile(
    r"^\s*(?:INIT|INITIAL)\s+(\d{2})/(\d{2})(\d{2})Z\s+"
    r"(\d+(?:\.\d+)?)([NS])\s+(\d+(?:\.\d+)?)([EW])\b", re.I | re.M,
)
ISSUE_RE = re.compile(
    r"^\s*(\d{1,4})\s+(AM|PM)\s+([A-Z]{2,4})\s+[A-Z]{3}\s+"
    r"([A-Z]{3})\s+(\d{1,2})\s+(\d{4})\s*$", re.I | re.M,
)
ADVISORY_RE = re.compile(r"DISCUSSION\s+(?:NUMBER|NO\.?)\s+(\d+)", re.I)
UTC_OFFSETS = dict(UTC=0, GMT=0, AST=-4, EDT=-4, EST=-5, CDT=-5,
                   CST=-6, MDT=-6, MST=-7, PDT=-7, PST=-8, HST=-10)
MONTHS = {name: number for number, name in enumerate(
    "JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC".split(), 1)}


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_source_discussions(paths):
    sources = defaultdict(list)
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            storm = json.loads(line)
            for discussion in storm["discussions"]:
                key = (int(storm["year"]), storm["name"], discussion["time"], text_sha(discussion["text"]))
                sources[key].append(dict(discussion, storm_id=storm["storm_id"].upper()))
    return sources


def load_source_sids(nc_path, source_ids):
    """Map ATCF IDs to unique MAIN-track SIDs; do not infer identity from images."""
    import h5py

    def decode(value):
        return value.tobytes().decode("ascii").rstrip("\x00 ")

    matches = defaultdict(set)
    years = {int(value[-4:]) + offset for value in source_ids for offset in (-1, 0, 1)}
    with h5py.File(nc_path, "r") as nc:
        seasons, track_types = nc["season"][:], nc["track_type"][:]
        sids, counts, atcf_ids = nc["sid"][:], nc["numobs"][:], nc["usa_atcf_id"]
        for index, season in enumerate(seasons):
            if int(season) not in years or decode(track_types[index]).upper() != "MAIN":
                continue
            sid = decode(sids[index])
            count = int(counts[index])
            aliases = {alias.upper() for row in atcf_ids[index, :count]
                       for alias in ATCF_RE.findall(decode(row))}
            for alias in aliases & source_ids:
                matches[alias].add(sid)
    return {key: next(iter(values)) for key, values in matches.items() if len(values) == 1}


def parse_discussion(source):
    text = source["text"]
    raw_time = datetime.fromisoformat(source["time"])
    issued = ISSUE_RE.findall(text)
    initial = INIT_RE.findall(text)
    if len(issued) != 1 or len(initial) != 1:
        raise ValueError("missing_or_ambiguous_body_time")
    clock, ampm, zone, month, day, year = issued[0]
    clock = int(clock)
    hour = (clock // 100) % 12 + (12 if ampm.upper() == "PM" else 0)
    issued_at = datetime(int(year), MONTHS[month.upper()], int(day), hour, clock % 100)
    issued_at -= timedelta(hours=UTC_OFFSETS[zone.upper()])
    day, hour, minute, lat, ns, lon, ew = initial[0]
    candidates = []
    for offset in (-1, 0, 1):
        month_number = issued_at.year * 12 + issued_at.month - 1 + offset
        try:
            candidates.append(datetime(month_number // 12, month_number % 12 + 1,
                                       int(day), int(hour), int(minute)))
        except ValueError:
            pass
    valid_at = min(candidates, key=lambda value: abs(value - issued_at))
    latitude = float(lat) * (-1 if ns.upper() == "S" else 1)
    longitude = float(lon) * (-1 if ew.upper() == "W" else 1)
    if abs(latitude) > 90 or abs(longitude) > 180:
        raise ValueError("invalid_source_position")
    flags = []
    if {value.upper() for value in ATCF_RE.findall(text[:700])} != {source["storm_id"]}:
        flags.append("header_storm_id_conflict")
    advisory = ADVISORY_RE.search(text)
    if advisory is None or int(advisory[1]) != int(source["forecast_id"]):
        flags.append("advisory_number_conflict")
    if abs((valid_at - issued_at).total_seconds()) > 90 * 60:
        flags.append("body_initial_time_conflict")
    raw_gap = abs((raw_time - issued_at).total_seconds()) / 60
    # NHC HANNA #6 explicitly states that it was sent early before landfall.
    early_hanna = (source["storm_id"] == "AL092014"
                   and raw_time == datetime(2014, 10, 27, 13, 21)
                   and valid_at == datetime(2014, 10, 27, 15)
                   and int(source["forecast_id"]) == 6)
    if raw_gap > 90 and not early_hanna:
        flags.append("raw_body_time_conflict")
    return valid_at, issued_at, latitude, longitude, flags, raw_gap, early_hanna


def distance_km(lat1, lon1, lat2, lon2):
    if not all(math.isfinite(value) for value in (lat1, lon1, lat2, lon2)):
        return float("inf")
    if abs(lat1) > 90 or abs(lat2) > 90:
        return float("inf")
    lat1, lon1, lat2, lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    value = math.sin((lat2 - lat1) / 2) ** 2
    value += math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(min(1.0, max(0.0, value))))


IMAGE_PATTERN = re.compile(r"(?P<sid>\d{7}[NS]\d{5})\.(?P<time>\d{12})\.npy")


@dataclass(frozen=True)
class ArchiveImage:
    time: datetime
    path: Path
    position: tuple[float, float] | None = None


def filename(path):
    return str(path).replace("\\", "/").rsplit("/", 1)[-1]


def observation_time(year, month, day, hour):
    hour = int(hour)
    return datetime(int(year), int(month), int(day), hour // 100, hour % 100)


def read_archive_images(grid, root, allowed_sids, years):
    if not root.is_dir():
        raise FileNotFoundError(f"Archive image root does not exist: {root}")
    indexed = defaultdict(set)
    columns = ["SID", "YEAR", "MONTH", "DAY", "HOUR", "PATH", "LAT", "LON"]
    for sid, year, month, day, hour, path, lat, lon in grid[columns].itertuples(index=False, name=None):
        sid = str(sid)
        if sid not in allowed_sids:
            continue
        timestamp = observation_time(year, month, day, hour)
        name = filename(path)
        if name != f"{sid}.{timestamp:%Y%m%d%H%M}.npy":
            continue
        if pd.notna(lat) and pd.notna(lon) and abs(float(lat)) <= 90 and abs(float(lon)) <= 180:
            indexed[(sid, name)].add((float(lat), float(lon)))

    archive = {}
    for sid in sorted(allowed_sids):
        images = []
        for path in sorted((root / sid).glob("*.npy")):
            match = IMAGE_PATTERN.fullmatch(path.name)
            if not match or match["sid"] != sid or not path.is_file():
                continue
            timestamp = datetime.strptime(match["time"], "%Y%m%d%H%M")
            if not years[0] <= timestamp.year <= years[1]:
                continue
            positions = indexed.get((sid, path.name), set())
            position = next(iter(positions)) if len(positions) == 1 else None
            images.append(ArchiveImage(timestamp, path, position))
        if images:
            archive[sid] = images
    return archive


def read_ir(path):
    """Return the unscaled IR plane and valid-pixel mask, or its rejection reason."""
    try:
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        if array.ndim != 3 or not all(array.shape) or array.dtype.kind not in "fiu":
            return None, None, "invalid_image_array"
        ir = np.asarray(array[:1], dtype=np.float32)
    except (EOFError, ValueError):
        return None, None, "invalid_image_array"
    valid = np.isfinite(ir) & (ir >= 0)
    if not valid.any():
        return None, None, "no_valid_ir_pixels"
    usable = ir[valid]
    if usable.min() == usable.max():
        return None, None, "constant_valid_ir_pixels"
    return ir, valid, None


def match_records(records, sources, source_sids, archive, allowed_sids, years):
    audit, groups, eligible = [], defaultdict(list), defaultdict(list)
    quality = {}
    for record in sorted(records, key=lambda item: int(item["id"])):
        old_id = int(record["id"])
        digest = text_sha(record["discussion_text"])
        entry = {"old_id": old_id, "status": "excluded", "text_sha256": digest,
                 "old_image": filename(record["match_satelite_img_path"])}
        audit.append(entry)
        key = (int(record["year"]), record["tc_name"], record["discussion_time"], digest)
        matches = sources.get(key, [])
        if len(matches) != 1:
            entry["reason"] = "missing_or_ambiguous_raw_source"
            continue
        source = matches[0]
        sid = source_sids.get(source["storm_id"])
        entry.update(source_storm_id=source["storm_id"], source_sid=sid)
        try:
            init, issued, lat, lon, flags, raw_gap, _ = parse_discussion(source)
            listed = datetime.fromisoformat(source["time"])
        except (ValueError, KeyError) as error:
            entry["reason"] = f"unresolved_body_time:{error}"
            continue
        entry.update(valid_time=init.isoformat(), body_issued_at=issued.isoformat(),
                     raw_listed_at=listed.isoformat(), source_lat=lat, source_lon=lon, flags=flags)
        group = (sid, init, digest)
        groups[group].append(entry)
        if sid is None:
            entry["reason"] = "unresolved_source_sid"
            continue
        if flags:
            entry["reason"] = "source_time_or_advisory_conflict"
            continue
        if sid not in allowed_sids or not years[0] <= init.year <= years[1]:
            entry["reason"] = "outside_historical_years_or_test_sid"
            continue
        if sid not in archive:
            entry["reason"] = "no_local_source_image"
            continue
        candidates = []
        for image in archive[sid]:
            gap = abs((image.time - init).total_seconds()) / 60
            distance = distance_km(lat, lon, *image.position) if image.position is not None else None
            candidates.append((gap, distance, image))
        candidates.sort(key=lambda item: (item[0], item[1] if item[1] is not None else math.inf,
                                          item[2].time, item[2].path.name))
        rejected = []
        for gap, distance, image in candidates:
            if image.path not in quality:
                _, valid, reason = read_ir(image.path)
                quality[image.path] = (reason, 0 if reason else int(valid.size - valid.sum()))
            reason, invalid_count = quality[image.path]
            if reason is None:
                break
            rejected.append({"image": image.path.name, "reason": reason})
        else:
            entry.update(reason="no_usable_source_image", rejected_images=rejected)
            continue
        available = max(issued, listed, image.time)
        relative_image = f"{sid}/{image.path.name}"
        entry.update(image_path=relative_image, image_time=image.time.isoformat(),
                     available_at=available.isoformat(), gap_minutes=gap, distance_km=distance,
                     invalid_ir_pixels=invalid_count, rejected_images=rejected)
        if not isinstance(record.get("llama_summary"), str) or not record["llama_summary"].strip():
            entry["reason"] = "missing_summary"
            continue
        paired = dict(record, source_storm_id=source["storm_id"], source_sid=sid,
                      discussion_valid_time=init.isoformat(), discussion_issued_at=issued.isoformat(),
                      raw_listed_at=listed.isoformat(), available_at=available.isoformat(),
                      source_text_sha256=digest, match_satelite_img_path=relative_image,
                      match_record_time=image.time.isoformat(sep=" "), pairing_gap_minutes=gap,
                      pairing_distance_km=distance, invalid_ir_pixels=invalid_count)
        paired.pop("gridsat_embedding", None)
        eligible[group].append((raw_gap, old_id, paired))

    selected = []
    for group, candidates in eligible.items():
        _, old_id, record = min(candidates, key=lambda candidate: candidate[:2])
        record["alias_old_ids"] = [row["old_id"] for row in groups[group] if row["old_id"] != old_id]
        for row in groups[group]:
            row.update(canonical_id=old_id, status="retained" if row["old_id"] == old_id else "duplicate",
                       reason="eligible" if row["old_id"] == old_id else "same_source_time_and_text")
        selected.append(record)
    return sorted(selected, key=lambda item: int(item["id"])), audit

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summaries", type=Path, required=True, help="Refined discussion JSONL or .pt")
    parser.add_argument("--nhc-dir", type=Path, required=True, help="Directory with nhc_discussions_*.jsonl")
    parser.add_argument("--ibtracs-nc", type=Path, required=True)
    parser.add_argument("--gridsat-index", type=Path, required=True, help="Historical GridSat CSV with positions")
    parser.add_argument("--image-root", type=Path, required=True, help="Historical GridSat NPY directory")
    parser.add_argument("--split-manifest", type=Path, default=Path("data/splits/cyclone_seed42.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    import torch

    output = args.output_dir
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {output}")
    listings = sorted(args.nhc_dir.glob("nhc_discussions_*.jsonl"))
    if not listings:
        raise FileNotFoundError(f"No nhc_discussions_*.jsonl in {args.nhc_dir}")
    sources = load_source_discussions(listings)
    source_ids = {discussion["storm_id"] for group in sources.values() for discussion in group}
    source_sids = load_source_sids(args.ibtracs_nc, source_ids)
    manifest = json.loads(args.split_manifest.read_text(encoding="utf-8"))
    allowed_sids = set(source_sids.values()) - set(manifest["sids"]["test"])
    years = manifest["years"]["train"]
    archive = read_archive_images(pd.read_csv(args.gridsat_index), args.image_root, allowed_sids, years)

    if args.summaries.suffix == ".jsonl":
        with args.summaries.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
    else:
        records = torch.load(args.summaries, map_location="cpu", weights_only=True)
    if len({int(record["id"]) for record in records}) != len(records):
        raise ValueError("Discussion IDs must be unique")
    selected, audit = match_records(records, sources, source_sids, archive, allowed_sids, years)
    if not selected:
        raise ValueError("No eligible discussions. Check the input snapshots and historical imagery.")

    output.mkdir(parents=True, exist_ok=True)
    torch.save(selected, output / "paired_discussions.pt")
    with (output / "pairing_manifest.jsonl").open("x", encoding="utf-8") as handle:
        for record in audit:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Paired {len(selected)} of {len(records)} discussions: {dict(Counter(row['status'] for row in audit))}")


if __name__ == "__main__":
    main()
