"""Crop local GridSat-B1 NetCDF files around IBTrACS storm observations."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

import numpy as np

from data_preparation.observations.build import finite_number, image_path, read_ibtracs


CHANNELS = ("irwin_cdr", "irwvp", "vschn")
INDEX_COLUMNS = ("SID", "NAME", "BASIN", "YEAR", "MONTH", "DAY", "HOUR", "PATH", "LAT", "LON")


def crop_grid(planes, latitudes, longitudes, latitude, longitude):
    if not min(latitudes[0], latitudes[-1]) <= latitude <= max(latitudes[0], latitudes[-1]):
        raise ValueError("Storm center is outside the GridSat latitude range")
    offsets = np.arange(-150, 151)
    row = np.argmin(np.abs(latitudes - latitude))
    column = np.argmin(np.abs((longitudes - longitude + 180) % 360 - 180))
    rows = row + (offsets if latitudes[0] > latitudes[-1] else -offsets)
    columns = (column + (offsets if longitudes[0] < longitudes[-1] else -offsets)) % len(longitudes)
    valid_rows = (rows >= 0) & (rows < len(latitudes))
    crop = np.full((len(CHANNELS), len(offsets), len(offsets)), np.nan, dtype=np.float32)
    crop[:, valid_rows, :] = planes[:, rows[valid_rows, None], columns]
    return crop


def prepare_crop(crop):
    infrared = crop[0]
    missing = ~np.isfinite(infrared) | (infrared < 0)
    if missing.any():
        if missing.all():
            raise ValueError("GridSat crop has no valid infrared values")
        from sklearn.impute import KNNImputer

        completed = KNNImputer(n_neighbors=5, weights="uniform").fit_transform(
            np.where(missing, np.nan, infrared)
        )
        if completed.shape != infrared.shape or not np.isfinite(completed).all():
            raise ValueError("GridSat infrared imputation could not fill the entire crop")
        crop[0] = completed
    # Fill the infrared band before taking the same center window used for archived 301-pixel crops.
    return np.ascontiguousarray(crop[:, 22:278, 22:278])


def prepare(args):
    try:
        from netCDF4 import Dataset
    except ImportError as error:
        raise ValueError("Install netCDF4 to read local GridSat NetCDF files.") from error

    observations = defaultdict(dict)
    for row, sid, time in read_ibtracs(args.ibtracs_csv):
        if not args.start_year <= time.year <= args.end_year:
            continue
        if time.hour % 3 or time.minute or time.second or time.microsecond:
            continue
        latitude, longitude = finite_number(row["LAT"]), finite_number(row["LON"])
        if latitude is not None and longitude is not None and finite_number(row["USA_WIND"]) is not None:
            name = (row.get("NAME") or "").strip().upper()
            basin = (row.get("BASIN") or "").strip().upper()
            location = (latitude, longitude, name, "N_A" if basin == "NA" else basin)
            if observations[time].setdefault(sid, location) != location:
                raise ValueError(f"Conflicting GridSat centers for {sid} at {time:%Y-%m-%d %H:%M} UTC")

    written = 0
    existing = 0
    missing_frames = 0
    invalid_crops = 0
    for time, storms in observations.items():
        pending = []
        for sid, (latitude, longitude, _, _) in storms.items():
            destination = args.output_dir / image_path(sid, time)
            if destination.is_file():
                existing += 1
            else:
                pending.append((destination, latitude, longitude))
        if not pending:
            continue
        filename = f"GRIDSAT-B1.{time:%Y.%m.%d.%H}.v02r01.nc"
        frame_path = args.input_dir / filename
        if not frame_path.is_file():
            frame_path = args.input_dir / f"{time:%Y}" / filename
            if not frame_path.is_file():
                missing_frames += 1
                continue
        with Dataset(frame_path, "r") as dataset:
            latitudes = np.asarray(dataset.variables["lat"][:])
            longitudes = np.asarray(dataset.variables["lon"][:])
            # netCDF4 decodes scale factors and offsets; masked samples are carried as NaN.
            planes = np.stack([
                np.ma.asarray(dataset.variables[name][0, :, :], dtype=np.float32).filled(np.nan)
                for name in CHANNELS
            ])
        for destination, latitude, longitude in pending:
            try:
                crop = prepare_crop(crop_grid(planes, latitudes, longitudes, latitude, longitude))
            except ValueError as error:
                invalid_crops += 1
                print(f"Skipped {destination.name}: {error}", file=sys.stderr)
                continue
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                np.save(stream, crop, allow_pickle=False)
            written += 1
    if not (written or existing):
        raise ValueError(f"No GridSat crops were produced. Missing NetCDF frames: {missing_frames}. "
                         f"Invalid crops: {invalid_crops}.")
    print(f"Wrote {written:,} arrays; skipped {existing:,} existing arrays, "
          f"{missing_frames:,} missing NetCDF frames, and {invalid_crops:,} invalid crops.")
    if args.index_output is not None:
        args.index_output.parent.mkdir(parents=True, exist_ok=True)
        with args.index_output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(INDEX_COLUMNS)
            for time, storms in observations.items():
                for sid, (latitude, longitude, name, basin) in storms.items():
                    path = args.output_dir / image_path(sid, time)
                    if path.is_file():
                        writer.writerow((sid, name, basin, time.year, time.month, time.day, time.hour * 100,
                                         path.as_posix(), latitude, longitude))
        print(f"Saved GridSat crop index to {args.index_output}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ibtracs-csv", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True, help="Local GridSat-B1 NetCDF input directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="Crop directory for <SID>/*.npy outputs")
    parser.add_argument("--index-output", type=Path, help="Optional CSV index of existing and generated crops")
    parser.add_argument("--start-year", type=int, default=2010)
    parser.add_argument("--end-year", type=int, default=2020)
    args = parser.parse_args(argv)
    if args.start_year > args.end_year:
        parser.error("--start-year must be no later than --end-year")
    if args.index_output is not None and args.index_output.exists():
        parser.error(f"Index output already exists: {args.index_output}")
    try:
        prepare(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
