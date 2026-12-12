# Data preparation

The [quick start](../README.md#quick-start) uses the prepared arrays, aligned observation table, cyclone split, and frozen discussion archive. The commands below document how to prepare the source data and rebuild retrieval inputs. Run them from the repository root after setting up the Conda environment in the quick start.

## Source inputs

| Input | Suggested local path | Source |
| --- | --- | --- |
| GridSat-B1 NetCDF files | `outputs/data_preparation/raw/gridsat/` | [NOAA GridSat-B1](https://www.ncei.noaa.gov/products/climate-data-records/geostationary-IR-channel-brightness-temperature) |
| IBTrACS v04r01 CSV and NetCDF | `outputs/data_preparation/raw/ibtracs.ALL.list.v04r01.csv` and `outputs/data_preparation/raw/IBTrACS.ALL.v04r01.nc` | [NOAA IBTrACS](https://www.ncei.noaa.gov/products/international-best-track-archive) |
| TIGGE control forecasts | `outputs/data_preparation/tigge_grib/` | [TIGGE forecasts on the ECMWF Data Store](https://ecds.ecmwf.int/datasets/tigge-forecasts) |
| NHC Tropical Cyclone Discussion listings for 2010–2017 | `outputs/data_preparation/nhc/` | [NHC advisory archive](https://www.nhc.noaa.gov/data/) |
| Historical GridSat NPY images | `outputs/data_preparation/gridsat/` | The archive image keys used in the experiment are listed in [historical_pairings.csv](retrieval/historical_pairings.csv). |

Install the dependencies for the stages you want to run. GridSat uses `netCDF4`. TIGGE uses `cdsapi>=0.7.7` for downloads and `pygrib` for conversion. Historical discussion download and pairing use `tropycal` and `h5py`, respectively. Regenerating summaries uses the `openai` package and a locally configured `OPENAI_API_KEY`.

## Prepare GridSat and TIGGE arrays

GridSat reads `irwin_cdr`, `irwvp`, and `vschn` from the NetCDF files and takes a storm-centered crop. The script keeps the channels in that order and crops the center 256 × 256 pixels. Use `--index-output` to record the sample coordinates and times for historical retrieval pairing. The complete processing order of the released infrared arrays has yet to be verified against the original NetCDF files. Use the ModelScope arrays for the published test.

```bash
WORK=outputs/data_preparation

python -m data_preparation.gridsat.prepare \
  --ibtracs-csv "$WORK/raw/ibtracs.ALL.list.v04r01.csv" \
  --input-dir "$WORK/raw/gridsat" \
  --output-dir "$WORK/gridsat" \
  --index-output "$WORK/gridsat_index.csv"
```

The TIGGE download reads storm locations and valid times from the observation CSV. It requests the NCEP control forecast initialized six hours before each observation. The converter uses the 1,000 hPa temperature, specific humidity, and geopotential height fields in that order. It removes the last row and column and saves a `(3, 72, 72)` array per observation. Configure the ECDS client locally and accept the dataset terms before downloading. Existing GRIB files can go straight to conversion. [ECDS API setup](https://ecds.ecmwf.int/how-to-api)

```bash
python -m data_preparation.tigge.download \
  --observations data/rag/aligned_rag_inputs.csv \
  --output-dir "$WORK/tigge_grib"

python -m data_preparation.tigge.convert \
  --input-dir "$WORK/tigge_grib" \
  --output-dir "$WORK/tigge_npy"
```

## Build the paired observation table

The raw-data command matches GridSat and TIGGE arrays by cyclone SID and UTC valid time. It reads wind in knots from `USA_WIND` and pressure in hPa from `USA_PRES`. It reports unmatched rows and unavailable fields. A newer IBTrACS snapshot can differ in coverage and pressure values. For the published inputs, use the repository's table or pass `--reference-csv data/rag/aligned_rag_inputs.csv` with the ModelScope arrays to copy the original rows and descriptions after checking image availability.

```bash
python -m data_preparation.observations.build \
  --gridsat-dir "$WORK/gridsat" \
  --tigge-dir "$WORK/tigge_npy" \
  --ibtracs-csv "$WORK/raw/ibtracs.ALL.list.v04r01.csv" \
  --output "$WORK/observations.csv"
```

## Rebuild the retrieval archive

The released `data/rag/TCD_records_revision.pt` holds the 5,409 historical discussions, their refined summaries, image pairings, and retrieval embeddings. With the historical images in place, the following command re-encodes the frozen pairings. The encoder weights come from ModelScope, and the retrieval-specific ViT architecture and image processor configuration are bundled here. The GridSat and TIGGE arrays paired for the test cover a different set of frames than the historical archive.

```bash
GRID_ENCODER=checkpoints/pretrain_vit/vit-base-patch16-224-gridsat-pretrained.pth

python -m data_preparation.retrieval.build archive \
  --source-archive data/rag/TCD_records_revision.pt \
  --image-root "$WORK/gridsat" \
  --encoder "$GRID_ENCODER" \
  --output "$WORK/retrieval_archive.pt"
```

To generate the retrieval columns for the published observation table, rank either the frozen archive or the rebuilt archive with the released query images. Retrieval encodes the infrared channel and selects the candidate with highest cosine similarity. Each candidate becomes available at the latest of the NHC issue time, the NHC listing time, and the paired image time. It must be available strictly before the query, and the query image itself is excluded. A query without a match has ID `-1` and hit count `0`.

```bash
python -m data_preparation.retrieval.build rank \
  --archive data/rag/TCD_records_revision.pt \
  --observations data/rag/aligned_rag_inputs.csv \
  --image-root data/GridSat_B1_new_TIGGE_npy \
  --encoder "$GRID_ENCODER" \
  --output "$WORK/aligned_rag_inputs.csv"
```

### Recreate the discussion pairings and summaries

To start from NHC advisories, fetch the North Atlantic and East Pacific listings. Select the source discussions with the historical GridSat index and then apply the [original refinement prompt](refinement/refinement_prompt.md). The recorded generation used `gpt-6-luna`, the first 3,000 characters of each discussion, a target below 50 words, and one retry after a format failure. New API generations can yield different summaries. The released archive includes the original summaries used for training and testing.

```bash
python -m data_preparation.refinement.prepare_discussions download \
  --output-dir "$WORK/nhc"

python -m data_preparation.refinement.prepare_discussions select \
  --nhc-dir "$WORK/nhc" \
  --gridsat-index "$WORK/gridsat_index.csv" \
  --output "$WORK/discussions.jsonl"

python -m data_preparation.refinement.refine_discussions \
  --input "$WORK/discussions.jsonl" \
  --output "$WORK/refined_discussions.jsonl"

python -m data_preparation.retrieval.pair_history \
  --summaries "$WORK/refined_discussions.jsonl" \
  --nhc-dir "$WORK/nhc" \
  --ibtracs-nc "$WORK/raw/IBTrACS.ALL.v04r01.nc" \
  --gridsat-index "$WORK/gridsat_index.csv" \
  --image-root "$WORK/gridsat" \
  --output-dir "$WORK/pairings"
```

The pairing step maps NHC storm IDs to IBTrACS main tracks, excludes test cyclones, and chooses the nearest usable image for the same cyclone by the discussion's initial time. It deduplicates identical discussions by cyclone, initial time, and text. To embed those pairings, pass `"$WORK/pairings/paired_discussions.pt"` as `--source-archive` to the archive command.
