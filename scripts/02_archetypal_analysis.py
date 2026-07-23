"""
Archetypal analysis of NDVI spectral signatures.

Identifies vegetation functional types by applying Principal Convex Hull
Analysis (Mørup and Hansen 2012; Bruzzone and Easdale 2021) to the
matrix of pixel-level Lomb-Scargle power spectra derived from the
Sentinel-2 NDVI time series.

Pipeline
--------
1. Load the NDVI stack. Identify pixels with enough valid observations.
2. Filter each pixel's NDVI series with the GMM procedure from
   `_gmm_filter.py` (same as script 01).
3. Compute a Lomb-Scargle periodogram for each filtered series on a
   frequency grid spanning 1 month to 5 years.
4. Assemble a spectral matrix M of shape (n_frequencies, n_valid_pixels).
5. Run PCHA on M with the requested number of archetypes.
6. Identify the archetypoid pixel for each archetype using
   A_k = argmax_i (S_ki * C_ik)
   as defined in Equation 2 of the manuscript.

Model selection
---------------
The number of archetypes (noc) can be swept over a range with
``--sweep-k``. For each candidate k, PCHA is run and SSE, variance
explained, and an approximate BIC are reported. Selection was performed
externally in the original analysis; k = 5 is used as the default for
the main run to match the manuscript.

Usage
-----
python 02_archetypal_analysis.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --output-dir results \
    [--noc 5] [--delta 0.1] [--sweep-k 3 8]

Reference
---------
Mørup, M. and Hansen, L.K. (2012) Archetypal analysis for machine
learning and data mining. Neurocomputing 80, 54-63.
"""

import argparse
import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy.signal import lombscargle

# py_pcha targets NumPy 1.x; monkeypatch for NumPy 2.x compatibility.
np.mat = np.asmatrix  # noqa: NPY002
from py_pcha import PCHA

sys.path.append(str(Path(__file__).parent))
from _gmm_filter import filter_series


# ---------------------------------------------------------------------------
# Frequency grid: 1 month to 5 years.
# ---------------------------------------------------------------------------

FREQ_MIN_CYC_YEAR = 0.2   # 1 / 5 years
FREQ_MAX_CYC_YEAR = 12.0  # 1 / (1 month)
N_FREQUENCIES = 100
FREQ_GRID_CYC_YEAR = np.linspace(FREQ_MIN_CYC_YEAR, FREQ_MAX_CYC_YEAR,
                                  N_FREQUENCIES)
# scipy.signal.lombscargle expects angular frequencies (rad/unit-time).
# Time in years; angular freq = 2*pi * cycles per year.
ANGULAR_FREQ_GRID = 2 * np.pi * FREQ_GRID_CYC_YEAR

MIN_VALID_OBS = 30


# ---------------------------------------------------------------------------
# Per-pixel spectral processing
# ---------------------------------------------------------------------------

def compute_pixel_spectrum(t_years, ndvi_pixel):
    """Filter one pixel's NDVI series and compute its Lomb-Scargle spectrum.

    Returns ``None`` if the pixel does not have enough valid observations
    after filtering. Otherwise returns the normalised power spectrum on the
    global ``FREQ_GRID_CYC_YEAR``.
    """
    valid = ndvi_pixel > 0
    if valid.sum() < MIN_VALID_OBS:
        return None

    t_valid = t_years[valid]
    v_valid = ndvi_pixel[valid].astype(float)
    keep = filter_series(t_valid, v_valid)
    if keep.sum() < MIN_VALID_OBS:
        return None

    t_kept = t_valid[keep]
    v_kept = v_valid[keep]
    v_centered = v_kept - v_kept.mean()

    power = lombscargle(t_kept, v_centered, ANGULAR_FREQ_GRID, normalize=True)
    return power


def build_spectral_matrix(stack, t_years):
    """Compute Lomb-Scargle spectra for every pixel in the stack.

    Returns
    -------
    M : ndarray, shape (n_frequencies, n_valid_pixels)
        Spectral matrix ready for PCHA.
    pixel_coords : ndarray, shape (n_valid_pixels, 2)
        (row, col) coordinates for each column of M.
    """
    _, n_rows, n_cols = stack.shape
    powers = []
    coords = []

    total = n_rows * n_cols
    reported = 0
    for row in range(n_rows):
        for col in range(n_cols):
            pixel = stack[:, row, col].astype(float)
            power = compute_pixel_spectrum(t_years, pixel)
            if power is not None:
                powers.append(power)
                coords.append((row, col))
        done = (row + 1) * n_cols
        if done - reported > total / 20:
            print(f"  spectra: {done}/{total} pixels processed "
                  f"({len(powers)} valid)")
            reported = done

    M = np.array(powers).T  # (n_freqs, n_valid_pixels)
    return M, np.array(coords, dtype=int)


# ---------------------------------------------------------------------------
# Archetypoid identification
# ---------------------------------------------------------------------------

def identify_archetypoids(S, C, tol=1e-6):
    """Apply Eq. 2 of the manuscript: A_k = argmax_i (S_ki * C_ik).

    Returns a list of length noc; each entry is an array of pixel indices
    (columns of the spectral matrix) whose product ``S_ki * C_ik`` equals
    the maximum for that archetype within tolerance ``tol``. When ties
    are absent this array has a single element; the manuscript notes that
    Archetype 5 has seven tied archetypoids in the original analysis.
    """
    S_arr = np.asarray(S)            # (noc, n_pixels)
    C_arr = np.asarray(C).T          # transpose to (noc, n_pixels)
    product = S_arr * C_arr          # elementwise
    result = []
    for k in range(product.shape[0]):
        row = product[k, :]
        max_val = row.max()
        ties = np.flatnonzero(row >= max_val - tol)
        result.append(ties)
    return result


# ---------------------------------------------------------------------------
# Model selection diagnostics
# ---------------------------------------------------------------------------

def approximate_bic(SSE, n_pixels, n_freqs, noc):
    """Rough BIC for PCHA. Treats residuals as Gaussian and complexity as
    proportional to noc * (n_pixels + n_freqs).

    Not a rigorous derivation for constrained AA; use as a relative
    comparison across noc values only.
    """
    n = n_pixels * n_freqs
    p = noc * (n_pixels + n_freqs)
    return n * np.log(float(SSE) / n) + p * np.log(n)


def sweep_k(M, k_range, delta, seed):
    """Run PCHA for each k in ``k_range``; return a diagnostics DataFrame."""
    n_freqs, n_pixels = M.shape
    rows = []
    for k in k_range:
        np.random.seed(seed)
        _, _, _, SSE, varexpl = PCHA(M, noc=k, delta=delta)
        rows.append({
            "noc": k,
            "SSE": float(SSE),
            "varexpl": float(varexpl),
            "BIC_approx": approximate_bic(SSE, n_pixels, n_freqs, k),
        })
        print(f"  k={k}: SSE={float(SSE):.4f}, varexpl={float(varexpl):.4f}, "
              f"BIC_approx={rows[-1]['BIC_approx']:.1f}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--stack", type=Path, required=True,
                        help="Multi-band NDVI GeoTIFF (bands = dates).")
    parser.add_argument("--dates", type=Path, required=True,
                        help="CSV with column 'fecha' (YYYY-MM-DD).")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Root output directory.")
    parser.add_argument("--noc", type=int, default=5,
                        help="Number of archetypes for the main run.")
    parser.add_argument("--delta", type=float, default=0.1,
                        help="PCHA slack parameter (see py_pcha docs).")
    parser.add_argument("--sweep-k", type=int, nargs=2, metavar=("MIN", "MAX"),
                        help="If set, run PCHA for each k in [MIN, MAX] "
                             "and save a diagnostics CSV. Does not replace "
                             "the main run at --noc.")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.random.seed(args.seed)

    # 1-2. Load data and compute time coordinate in years.
    dates = pd.to_datetime(pd.read_csv(args.dates)["fecha"]).dt.date
    origin = datetime.date(dates.iloc[0].year, 1, 1)
    t_years = np.array([(d - origin).days for d in dates]) / 365.25

    with rasterio.open(args.stack) as src:
        stack = src.read()
    if stack.shape[0] != len(dates):
        raise ValueError(
            f"Stack has {stack.shape[0]} bands but {len(dates)} dates; "
            f"they must correspond one-to-one."
        )

    print(f"Computing per-pixel Lomb-Scargle spectra "
          f"({stack.shape[1]}x{stack.shape[2]} pixels)...")
    M, pixel_coords = build_spectral_matrix(stack, t_years)
    n_freqs, n_pixels = M.shape
    print(f"Spectral matrix: {n_freqs} frequencies x {n_pixels} valid pixels")

    # 3. Optional k sweep for diagnostics.
    if args.sweep_k is not None:
        k_min, k_max = args.sweep_k
        print(f"\nSweeping k = {k_min}..{k_max} ...")
        diag = sweep_k(M, range(k_min, k_max + 1), args.delta, args.seed)
        diag_path = args.output_dir / "archetypal_k_sweep.csv"
        diag.to_csv(diag_path, index=False)
        print(f"Wrote {diag_path}")

    # 4. Main PCHA run at args.noc.
    print(f"\nRunning PCHA with noc = {args.noc} ...")
    np.random.seed(args.seed)
    XC, S, C, SSE, varexpl = PCHA(M, noc=args.noc, delta=args.delta)
    print(f"  SSE={float(SSE):.4f}, variance explained={float(varexpl):.4f}")

    # 5. Save archetype weights per pixel.
    weights_df = pd.DataFrame(pixel_coords, columns=["row", "col"])
    S_arr = np.asarray(S)  # (noc, n_pixels)
    for k in range(args.noc):
        weights_df[f"w_AT{k + 1}"] = S_arr[k, :]
    weights_path = args.output_dir / "archetype_weights.csv"
    weights_df.to_csv(weights_path, index=False)
    print(f"Wrote {weights_path}")

    # 6. Identify archetypoids (Eq. 2 of the manuscript). Ties are retained
    # so that Archetype 5 can capture multiple co-optimal pixels as in the
    # original analysis.
    archetypoid_ties = identify_archetypoids(S, C)
    arch_rows = []
    for k, ties in enumerate(archetypoid_ties):
        for i in ties:
            row, col = pixel_coords[i]
            arch_rows.append({"archetype": k + 1,
                              "row": int(row), "col": int(col)})
    arch_df = pd.DataFrame(arch_rows)

    # Overwrites the placeholder shipped in data/archetype_pixels.csv.
    arch_path = args.stack.parent / "archetype_pixels.csv"
    arch_df.to_csv(arch_path, index=False)
    print(f"Wrote {arch_path}")
    print("\nArchetypoid pixels:")
    print(arch_df.to_string(index=False))

    print(
        "\nNOTE: Archetype numbers 1..N above are assigned in the arbitrary "
        "order returned by PCHA. They do NOT necessarily correspond to the "
        "AT1..AT5 labels used in the manuscript. To reproduce the manuscript "
        "labelling, cross-check the archetypoid coordinates above against the "
        "manuscript's reference pixels:\n"
        "    AT1 ~ (row=92,  col=224)   temporarily flooded grasslands\n"
        "    AT2 ~ (row=250, col=67)    saline grasslands\n"
        "    AT3 ~ (row=56,  col=217)   permanent wetlands\n"
        "    AT4 ~ (row=58,  col=261)   transitional vegetation\n"
        "    AT5 ~ (row=311, col=94)    Gleditsia triacanthos stands\n"
        "and relabel the 'archetype' column of archetype_pixels.csv and the "
        "column names of archetype_weights.csv accordingly before running "
        "03_cross_spectral_analysis.py."
    )


if __name__ == "__main__":
    main()
