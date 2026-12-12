"""Build a paired observation table from local GridSat and TIGGE arrays."""

import argparse
import csv
from datetime import datetime, timezone
import io
import math
from pathlib import Path


GRID_DIRECTORY = "GridSat_B1_new_TIGGE_npy"
FROZEN_OBSERVATIONS = Path(__file__).resolve().parents[2] / "data/rag/aligned_rag_inputs.csv"
TABLE_COLUMNS = (
    "SID", "NAME", "BASIN", "LAT", "LON", "PRES", "YEAR", "MONTH", "DAY", "HOUR",
    "PATH", "WIND_SPEED", "SIMPSON_CLASSIFICATION", "CUR_TIME", "DATA_ID",
)


def read_ibtracs(path):
    """Read the IBTrACS CSV, skipping its units row and interpreting ISO_TIME as UTC."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"SID", "ISO_TIME", "LAT", "LON", "USA_WIND", "USA_PRES"}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"IBTrACS CSV is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            sid = (row["SID"] or "").strip()
            if not sid:
                continue
            if not sid.isalnum():
                raise ValueError(f"Invalid IBTrACS SID in row {reader.line_num}: {sid!r}")
            time = datetime.fromisoformat((row["ISO_TIME"] or "").strip())
            if time.tzinfo is None:
                time = time.replace(tzinfo=timezone.utc)
            yield row, sid, time.astimezone(timezone.utc)


def image_path(sid, time):
    return Path(sid) / f"{sid}.{time:%Y%m%d%H%M}.npy"


def finite_number(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def build_raw_table(args):
    rows = []
    seen = set()
    missing_pairs = 0
    missing_metadata = 0
    fields = [*TABLE_COLUMNS]
    for row, sid, time in read_ibtracs(args.ibtracs_csv):
        if not args.start_year <= time.year <= args.end_year:
            continue
        if time.hour % 6 or time.minute or time.second or time.microsecond:
            continue
        relative = image_path(sid, time)
        if not (args.gridsat_dir / relative).is_file() or not (args.tigge_dir / relative).is_file():
            missing_pairs += 1
            continue

        wind = finite_number(row["USA_WIND"])
        pressure = finite_number(row["USA_PRES"])
        latitude = finite_number(row["LAT"])
        longitude = finite_number(row["LON"])
        if wind is None or wind < 0 or pressure is None or pressure <= 0 or latitude is None or longitude is None:
            missing_metadata += 1
            continue
        data_id = f"{sid}_{time:%Y%m%d%H%M}"
        if data_id in seen:
            raise ValueError(f"Duplicate IBTrACS observation: {data_id}")
        seen.add(data_id)
        result = {
            "SID": sid, "NAME": row.get("NAME", ""), "BASIN": row.get("BASIN", ""),
            "LAT": latitude, "LON": longitude, "PRES": pressure,
            "YEAR": time.year, "MONTH": time.month, "DAY": time.day, "HOUR": time.hour * 100,
            "PATH": (Path("data") / GRID_DIRECTORY / relative).as_posix(),
            "WIND_SPEED": wind,
            "SIMPSON_CLASSIFICATION": sum(wind > boundary for boundary in (33, 63, 82, 95, 112, 136)),
            "CUR_TIME": time.strftime("%Y-%m-%d %H:%M:%S"), "DATA_ID": data_id,
        }
        if "expert_text" in row:
            result["expert_text"] = row["expert_text"]
            if "expert_text" not in fields:
                fields.append("expert_text")
        rows.append(result)

    if not rows:
        raise ValueError(f"No paired observations with complete IBTrACS metadata. "
                         f"Missing pairs: {missing_pairs}. Missing metadata: {missing_metadata}.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows):,} rows. Skipped {missing_pairs:,} without an image pair "
          f"and {missing_metadata:,} without valid wind, pressure or coordinates.")


def copy_frozen_table(args):
    reference = args.reference_csv or FROZEN_OBSERVATIONS
    content = reference.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    missing = {"SID", "YEAR", "MONTH", "DAY", "HOUR", "PRES", "PATH"}.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"Reference CSV is missing columns: {', '.join(sorted(missing))}")
    count = 0
    seen = set()
    for row in reader:
        sid = row["SID"].strip()
        if not sid.isalnum():
            raise ValueError(f"Invalid reference SID in row {reader.line_num}: {sid!r}")
        hour, minute = divmod(int(row["HOUR"]), 100)
        time = datetime(int(row["YEAR"]), int(row["MONTH"]), int(row["DAY"]), hour, minute, tzinfo=timezone.utc)
        relative = image_path(sid, time)
        if relative in seen:
            raise ValueError(f"Duplicate reference observation: {relative}")
        seen.add(relative)
        expected_path = (Path("data") / GRID_DIRECTORY / relative).as_posix()
        if row["PATH"] != expected_path or finite_number(row["PRES"]) is None:
            raise ValueError(f"Reference path or pressure does not match {relative}")
        for root in (args.gridsat_dir, args.tigge_dir):
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(f"Missing image for the frozen table: {path}")
        count += 1
    if not count:
        raise ValueError(f"Empty reference table: {reference}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as stream:
        stream.write(content)
    print(f"Verified {count:,} image pairs and copied the frozen table without changing its bytes.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gridsat-dir", type=Path, required=True, help="Directory of GridSat <SID>/*.npy files")
    parser.add_argument("--tigge-dir", type=Path, required=True, help="Directory of TIGGE <SID>/*.npy files")
    parser.add_argument("--output", type=Path, required=True, help="A new output CSV path")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--reference-csv", type=Path, help="Frozen reference CSV (default: the released table)")
    source.add_argument("--ibtracs-csv", type=Path, help="Build a new table using a raw IBTrACS CSV snapshot")
    parser.add_argument("--start-year", type=int, default=2010, help="First valid-time year for --ibtracs-csv")
    parser.add_argument("--end-year", type=int, default=2020, help="Last valid-time year for --ibtracs-csv")
    args = parser.parse_args(argv)
    if args.start_year > args.end_year:
        parser.error("--start-year must be no later than --end-year")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    try:
        if args.ibtracs_csv:
            build_raw_table(args)
        else:
            copy_frozen_table(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
