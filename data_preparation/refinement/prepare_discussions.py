"""Download NHC listings or select the discussion inputs for refinement."""

import argparse
import json
from pathlib import Path
import time

BASINS = {"north_atlantic": "N_A", "east_pacific": "EP"}
# The original enumeration order determines the published discussion IDs and fallback use.
LISTING_YEARS = (2013, 2011, 2016, 2010, 2015, 2014, 2012, 2017)


def download(args):
    from tropycal.tracks import TrackDataset

    tracks = {basin: TrackDataset(basin=basin, source="hurdat", include_btk=False) for basin in BASINS}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for year in range(args.start_year, args.end_year + 1):
        output = args.output_dir / f"nhc_discussions_{year}.jsonl"
        if output.exists():
            print(f"Using existing {output}")
            continue

        storms = {}
        for basin, dataset in tracks.items():
            for storm_id in dataset.get_season(year).summary()["id"]:
                storm = dataset.get_storm(storm_id)
                if storm.basin not in BASINS:
                    continue
                try:
                    listing = storm.list_nhc_discussions()
                except (RuntimeError, ValueError) as error:
                    print(f"{storm_id}: {error}")
                    continue
                advisories = []
                for forecast_id, issued_at in zip(listing["id"], listing["utc_time"], strict=True):
                    response = storm.get_nhc_discussion(forecast=forecast_id)
                    advisories.append({
                        "time": issued_at.strftime("%Y-%m-%d %H:%M:%S"),
                        "forecast_id": int(forecast_id),
                        "text": response["text"] if isinstance(response, dict) else response,
                    })
                if advisories:
                    storms[storm_id] = dict(
                        basin=basin, name=storm.name, year=year, storm_id=storm_id, discussions=advisories
                    )
                time.sleep(0.5)
        write_jsonl(output, storms.values())
        print(f"{output}: {len(storms)} storms")


def select_discussions(storms, gridsat):
    import pandas as pd

    grid = gridsat.loc[gridsat["YEAR"].between(2010, 2017)].copy()
    grid["TIME"] = pd.to_datetime({
        "year": grid["YEAR"],
        "month": grid["MONTH"],
        "day": grid["DAY"],
        "hour": grid["HOUR"] // 100,
    })
    by_name = dict(tuple(grid.groupby("NAME", sort=False)))
    by_basin = dict(tuple(grid.groupby("BASIN", sort=False)))

    selected, used_images = [], set()
    for storm in storms:
        by_storm = by_name.get(storm["name"])
        candidates = by_storm if by_storm is not None else by_basin[BASINS[storm["basin"]]]
        for discussion in storm["discussions"]:
            listed = pd.Timestamp(discussion["time"])
            gaps = (candidates["TIME"] - listed).abs()
            nearest = candidates.loc[gaps.idxmin()]
            path = nearest["PATH"].replace("\\", "/")
            if by_storm is None and (abs(nearest["TIME"] - listed).total_seconds() >= 3600 or path in used_images):
                continue
            if by_storm is not None:
                used_images.add(path)
            selected.append({
                "id": len(selected) + 1,
                "basin": storm["basin"],
                "tc_name": storm["name"],
                "year": storm["year"],
                "discussion_id": f"{storm['name']}_{discussion['forecast_id']}",
                "discussion_time": discussion["time"],
                "discussion_text": discussion["text"],
                "match_satelite_img_path": "/".join(path.split("/")[-2:]),
                "match_record_time": nearest["TIME"].strftime("%Y-%m-%d %H:%M:%S"),
            })
    return selected


def write_jsonl(output, records):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def select(args):
    import pandas as pd

    storms = []
    for year in LISTING_YEARS:
        path = args.nhc_dir / f"nhc_discussions_{year}.jsonl"
        with path.open(encoding="utf-8") as handle:
            storms.extend(json.loads(line) for line in handle if line.strip())
    records = select_discussions(storms, pd.read_csv(args.gridsat_index))
    write_jsonl(args.output, records)
    print(f"{args.output}: {len(records)} discussions selected for refinement")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("download", help="Fetch the original basin and year coverage from NHC")
    fetch.add_argument("--output-dir", type=Path, required=True)
    fetch.add_argument("--start-year", type=int, default=2010)
    fetch.add_argument("--end-year", type=int, default=2017)
    fetch.set_defaults(run=download)

    choose = commands.add_parser("select", help="Recreate the input records for the refinement prompt")
    choose.add_argument("--nhc-dir", type=Path, required=True)
    choose.add_argument("--gridsat-index", type=Path, required=True)
    choose.add_argument("--output", type=Path, required=True)
    choose.set_defaults(run=select)
    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
