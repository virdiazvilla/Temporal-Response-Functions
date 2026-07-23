# Grassland and floodplain communities defined by temporal response functions

Analysis code and processed data supporting the manuscript:

> Díaz Villa, M.V.E., Bruzzone, O., Cagnone, M.F., Cristiano, P.M.
> *Grassland and floodplain communities defined by temporal response
> functions: a frequency-domain analysis of NDVI time series*.
> Applied Vegetation Science, submitted.

Ciervo de los Pantanos National Park, Buenos Aires, Argentina.

## What is here

```
├── README.md                       This file
├── requirements.txt                Python dependencies
├── data/
│   ├── ndvi_clip.tif               Sentinel-2 NDVI stack (405 bands, 2018-2024)
│   ├── ndvi_dates.csv              Dates corresponding to the stack bands
│   ├── environmental_data.csv      ERA5 daily variables + river height,
│                                   with 5-day moving averages
│   ├── river_campana_raw.csv       Raw upstream river height (SNIH)
│   ├── river_escobar_raw.csv       Raw downstream river height (SNIH)
│   └── archetype_pixels.csv        Coordinates of the 11 archetypal pixels
├── scripts/
│   ├── _gmm_filter.py              Shared GMM filter functions
│   ├── 01_ndvi_filtering.py        NDVI outlier filtering with GMM
│   ├── 02_archetypal_analysis.py   Archetypal analysis via py_pcha
│   └── 03_cross_spectral_analysis.py   Cross-spectral analysis + CRF metrics
└── results/                        Regenerable outputs (empty on first run)
```

## Data sources

Raw inputs to the analysis are all publicly available:

- **Sentinel-2 surface reflectance**: Copernicus Sentinel-2 Level-2A imagery
  (ESA), accessed via Google Earth Engine
  (Gorelick et al. 2017). The NDVI stack (`data/ndvi_clip.tif`) was
  generated from 405 cloud-filtered images acquired between 15 December 2018
  and 21 July 2024 over the study area.
- **ERA5 reanalysis**: hourly single-level fields
  (Hersbach et al. 2020, https://doi.org/10.24381/cds.adbb2d47), aggregated
  to daily values before computing 5-day moving averages.
- **River water level**: daily observations from the Argentine National
  Hydrological Information System (SNIH), stations Campana (upstream) and
  Escobar (downstream) on the Paraná de las Palmas river,
  https://snih.hidricosargentina.gob.ar. `river_*_raw.csv` are the direct
  SNIH downloads; the same series with 5-day moving averages appear in
  `environmental_data.csv` as `altura_campana_mm5` and
  `altura_escobar_mm5`.

## Pipeline

The analysis has three main computational steps. Scripts are numbered in
the order of execution.

```
01_ndvi_filtering.py         → filtered NDVI per pixel
02_archetypal_analysis.py    → archetype weights + archetypal pixels
03_cross_spectral_analysis.py → cross-power / phase spectra + CRF metrics (Table 2)
```

### Step 1 — NDVI outlier filtering

Applies a two-component Gaussian Mixture Model to residuals from a
sinusoidal-plus-quadratic trend fit (Mouret et al. 2022). Observations
classified as belonging to the outlier cluster are discarded (typically
sub-pixel clouds and shadows that survived Sentinel-2 Level-2A masking).

```bash
python scripts/01_ndvi_filtering.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --points data/archetype_pixels.csv \
    --output results/ndvi_filtered.csv
```

### Step 2 — Archetypal analysis

Applies Principal Convex Hull Analysis (PCHA; Mørup and Hansen 2012)
via the [py_pcha](https://github.com/ulfaslak/py_pcha) package to the
matrix of pixel-level Lomb-Scargle power spectra. Each pixel's NDVI
series is filtered with the same GMM procedure used in step 1 before
computing its spectrum on a frequency grid spanning 1 month to 5 years.

```bash
python scripts/02_archetypal_analysis.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --output-dir results \
    --noc 5
```

Outputs:

- `results/archetype_weights.csv` — one row per valid pixel, with
  `row`, `col`, and `w_AT1..w_AT5` (S-matrix entries).
- `data/archetype_pixels.csv` — coordinates of the archetypoid pixels
  identified by Eq. 2 of the manuscript, `A_k = argmax_i (S_ki * C_ik)`.
  Archetype 5 is expected to have multiple tied archetypoids.

Optional diagnostics: `--sweep-k MIN MAX` runs PCHA for each candidate
number of archetypes in the range and writes SSE, variance explained,
and an approximate BIC to `results/archetypal_k_sweep.csv`.

**Important**: PCHA returns archetypes in an arbitrary order. The output
labels `AT1..AT5` do not necessarily correspond to the AT1..AT5 labels
of the manuscript. After running step 2, inspect the archetypoid
coordinates and relabel `data/archetype_pixels.csv` and the `w_ATk`
column names in `results/archetype_weights.csv` to match the manuscript
convention (see the note printed by the script for the reference pixels).

### Step 3 — Cross-spectral analysis and CRF metrics

For each archetypal pixel and each environmental variable, computes the
cross-covariance function over ±N/2 lags, its FFT-based cross-power and
cross-phase spectra, and 95% Monte Carlo confidence intervals from
Gaussian surrogates (Theiler et al. 1992). NDVI values used in this step
are filtered on the fly with the same GMM procedure as in step 1.

Per-pixel spectra of the same archetype are then aggregated (arithmetic
mean of cross-power; circular mean of phase) into a single archetype
spectrum, from which the Community-level Response Function metrics
reported in Table 2 of the manuscript are computed: CP_max (peak coupling
with atmospheric drivers), τ_resp (response lag at CP_max), C_LF
(interannual cross-power with upstream river height), HLF (ratio of
interannual to annual-band power for upstream river height), and R_AH
(atmospheric-to-hydrological coupling ratio).

```bash
python scripts/03_cross_spectral_analysis.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --env data/environmental_data.csv \
    --archetypes data/archetype_pixels.csv \
    --output-dir results
```

Outputs:

- `results/cross_spectra/AT{n}_r{r}_c{c}__{var}.csv` — per-pixel spectra
  (one file per pixel × variable), with columns `frequency_cyc_per_year`,
  `cross_power`, `cross_phase_rad`, `ci_low_95`, `ci_high_95`.
- `results/cross_spectra/AT{n}__{var}.csv` — per-archetype aggregated
  spectra (one file per archetype × variable), same columns.
- `results/crf_metrics_table2.csv` — Table 2 of the manuscript.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data availability

Processed data supporting the results of this study, together with the
analysis code, are archived in this repository. Raw inputs are publicly
available from the sources listed under "Data sources" above.

## Licence

Code: MIT. Data: CC-BY 4.0.

## Contact

For questions about the analysis, contact
[virginiadv@ege.fcen.uba.ar](mailto:virginiadv@ege.fcen.uba.ar).
