"""Download NCEP TIGGE fields from the ECMWF Data Store for cyclone observations."""

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile


def cyclone_area(latitude, longitude):
    north, south = latitude + 18, latitude - 18
    west, east = longitude - 18, longitude + 18
    if not (-90 <= south <= north <= 90 and -180 <= longitude <= 360 and east <= 360):
        raise ValueError(f"The 36-degree cyclone window is outside the supported bounds: {latitude}, {longitude}")
    if west < -180:
        west += 360
        east += 360
    return "/".join(map(str, (north, west, south, east)))


def observation_requests(rows, start_year, end_year):
    for row in rows:
        year = int(row["YEAR"])
        hour = int(row["HOUR"])
        if not start_year <= year <= end_year or hour not in (0, 600, 1200, 1800):
            continue
        sid = row["SID"].strip()
        if not sid.isascii() or not sid.isalnum():
            raise ValueError(f"Invalid cyclone SID: {sid!r}")
        target = datetime(year, int(row["MONTH"]), int(row["DAY"]), hour // 100)
        initialized = target - timedelta(hours=6)
        path = Path(sid) / f"{sid}.{target:%Y%m%d%H%M}.grib"
        request = {
            "class": "ti",
            "date": initialized.strftime("%Y-%m-%d"),
            "time": initialized.strftime("%H:%M:%S"),
            "expver": "prod",
            "origin": "kwbc",
            "type": "cf",
            "step": "6",
            "levtype": "pl",
            "levelist": "1000",
            "param": "130/133/156",
            "grid": "0.5/0.5",
            "area": cyclone_area(float(row["LAT"]), float(row["LON"])),
        }
        yield path, request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--observations", required=True, type=Path, help="CSV with SID, UTC date, LAT and LON")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for SID subdirectories of GRIB files")
    parser.add_argument(
        "--years", nargs=2, type=int, metavar=("START", "END"), default=(2010, 2020),
        help="Inclusive observation years (default: 2010 2020)",
    )
    args = parser.parse_args()
    if args.years[0] > args.years[1]:
        parser.error("--years START must precede or equal END")

    client = None
    with args.observations.open(encoding="utf-8-sig", newline="") as observations:
        for relative_path, request in observation_requests(csv.DictReader(observations), *args.years):
            destination = args.output_dir / relative_path
            if destination.is_file():
                continue
            if client is None:
                import cdsapi

                client = cdsapi.Client()

            destination.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
            try:
                print(f"Downloading {destination}", flush=True)
                client.retrieve("tigge-forecasts", request, str(temporary))
                with temporary.open("rb") as downloaded:
                    if downloaded.read(4) != b"GRIB":
                        raise ValueError(f"ECDS did not return a GRIB file for {destination}")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
