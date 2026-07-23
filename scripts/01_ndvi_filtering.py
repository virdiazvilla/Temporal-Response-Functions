"""
NDVI outlier filtering using Gaussian Mixture Models.

Applies a two-component GMM to residuals from a sinusoidal-plus-quadratic
trend fit to the NDVI series, and classifies each observation as valid or
outlier (typically clouds, shadows, or sensor artefacts that survived
Sentinel-2 Level-2A masking).

The filtering procedure itself is defined in `_gmm_filter.py` and is also
applied on-the-fly by `03_cross_spectral_analysis.py`. This script is a
standalone tool for producing a filtered CSV for arbitrary pixel lists,
useful e.g. for downstream visualisation.

Usage
-----
python 01_ndvi_filtering.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --points data/archetype_pixels.csv \
    --output results/ndvi_filtered.csv
"""

import argparse
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

from _gmm_filter import filter_series


def load_dates(path):
    """Read dates CSV, return array of datetime.date."""
    df = pd.read_csv(path)
    return pd.to_datetime(df["fecha"]).dt.date.to_numpy()


def load_stack(path):
    """Read multi-band NDVI GeoTIFF; return array shaped (n_dates, rows, cols)."""
    with rasterio.open(path) as src:
        return src.read()


def load_points(path):
    """Read points CSV with columns 'row' and 'col' (integer pixel coords)."""
    df = pd.read_csv(path)
    return df[["row", "col"]].to_numpy(dtype=int)


def build_output(dates, stack, points):
    """Run GMM filter across all requested points; return a DataFrame."""
    origin = datetime.date(dates[0].year, 1, 1)
    t_years = np.array([(d - origin).days for d in dates]) / 365.25

    output = pd.DataFrame({"date": pd.to_datetime(dates)})
    for row, col in points:
        series = stack[:, row, col].astype(float)
        # Sentinel-2 Level-2A: negative NDVI is non-vegetation; treat as missing
        valid_input = series > 0
        if valid_input.sum() < 30:
            print(f"[warn] pixel (row={row}, col={col}): "
                  f"{valid_input.sum()} valid observations; skipping filter")
            output[f"r{row}_c{col}"] = np.where(valid_input, series, np.nan)
            continue

        keep = np.full(len(series), False)
        keep[valid_input] = filter_series(t_years[valid_input],
                                          series[valid_input])
        output[f"r{row}_c{col}"] = np.where(keep, series, np.nan)
        print(f"pixel (row={row}, col={col}): "
              f"{keep.sum()}/{len(series)} observations kept")

    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--stack", type=Path, required=True,
                        help="Multi-band NDVI GeoTIFF (bands = dates).")
    parser.add_argument("--dates", type=Path, required=True,
                        help="CSV with column 'fecha' (YYYY-MM-DD).")
    parser.add_argument("--points", type=Path, required=True,
                        help="CSV with columns 'row' and 'col' (pixel indices).")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output CSV with filtered NDVI series per point.")
    args = parser.parse_args()

    dates = load_dates(args.dates)
    stack = load_stack(args.stack)
    points = load_points(args.points)

    if stack.shape[0] != len(dates):
        raise ValueError(
            f"Stack has {stack.shape[0]} bands but dates file has {len(dates)} "
            f"entries. Bands must correspond one-to-one with dates."
        )

    output = build_output(dates, stack, points)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
