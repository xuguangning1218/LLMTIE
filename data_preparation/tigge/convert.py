"""Convert per-observation NCEP TIGGE GRIB files to the three-channel NumPy arrays."""

import argparse
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile


# GRIB2 discipline, category, and number in released channel order.
FIELD_CODES = ((0, 0, 0), (0, 1, 0), (0, 3, 5))


def read_grib(path):
    import numpy as np
    import pygrib

    sid, timestamp = path.stem.rsplit(".", 1)
    if sid != path.parent.name or len(timestamp) != 12:
        raise ValueError(f"Expected <SID>/<SID>.<YYYYMMDDHHMM>.grib: {path}")
    target = datetime.strptime(timestamp, "%Y%m%d%H%M")
    initialized = target - timedelta(hours=6)
    channels = {}
    with closing(pygrib.open(str(path))) as messages:
        for message in messages:
            field = (message["discipline"], message["parameterCategory"], message["parameterNumber"])
            if field not in FIELD_CODES or field in channels:
                raise ValueError(f"Unexpected or repeated GRIB field {field}: {path}")
            if (message["centre"] not in ("kwbc", 7)
                    or message["typeOfLevel"] != "isobaricInhPa" or message["level"] != 1000
                    or message["typeOfEnsembleForecast"] not in (0, 1) or message["perturbationNumber"] != 0
                    or message.analDate != initialized or message.validDate != target):
                raise ValueError(f"Expected a 1000 hPa NCEP control forecast valid at the filename time: {path}")
            values = message.values
            if (values.shape != (73, 73) or message["iDirectionIncrementInDegrees"] != 0.5
                    or message["jDirectionIncrementInDegrees"] != 0.5 or message["scanningMode"] != 0):
                raise ValueError(f"Expected the original 73-by-73 half-degree grid: {path}")
            channels[field] = values[:-1, :-1]

    if channels.keys() != set(FIELD_CODES):
        raise ValueError(f"Expected temperature, specific humidity and geopotential height: {path}")
    return np.array([channels[field] for field in FIELD_CODES], dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Directory containing <SID>/*.grib")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for <SID>/*.npy")
    args = parser.parse_args()
    inputs = sorted(args.input_dir.glob("*/*.grib"))
    if not inputs:
        parser.error(f"No <SID>/*.grib files found under {args.input_dir}")

    import numpy as np

    for path in inputs:
        output = args.output_dir / path.relative_to(args.input_dir).with_suffix(".npy")
        if output.is_file():
            continue
        pixels = read_grib(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(dir=output.parent, suffix=".part", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                np.save(stream, pixels)
            temporary.replace(output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"TIGGE arrays are available in {args.output_dir}")


if __name__ == "__main__":
    main()
