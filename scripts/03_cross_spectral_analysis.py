"""
Cross-spectral analysis between NDVI archetypes and environmental drivers,
and derivation of Community-level Response Function (CRF) metrics.

For each archetypal pixel and each environmental variable, the script
computes the cross-covariance function, the cross-power spectrum via FFT,
and the associated phase spectrum. Confidence intervals for cross-power
are obtained by Monte Carlo randomisation with Gaussian surrogates.
Pixel-level spectra of the same archetype are then aggregated (arithmetic
mean of cross-power; circular mean of phase) and used to derive the CRF
metrics reported in Table 2 of the manuscript.

Metric definitions
------------------
Frequency bands:
    low-frequency (LF):  f < 1 cyc/yr
    annual band:         0.9 <= f <= 1.2 cyc/yr

Driver grouping (per manuscript §Methods):
    atmospheric:  T (t2m), VPD
    hydrologic:   TP (precipitation), altura_campana, altura_escobar

Per-archetype metrics (Table 2):

    dominant_driver  Environmental variable with the highest cross-power
                     across all drivers × frequencies showing significant
                     coherence (power > 95% MC CI).

    fcouple          Frequency at which the dominant driver's cross-power
                     is maximum among significant frequencies.

    CPmax            Cross-power at fcouple for the dominant driver.

    tau_resp         Phase lag in days at fcouple, on the dominant driver:
                     tau = phi / (2*pi * fcouple) * 365. Negative values
                     indicate the driver leads NDVI.

    sign(phi)        Sign of the cross-phase at fcouple.

    CLF              Total cross-power integrated over f < 1 cyc/yr with
                     altura_campana (upstream river height).

    HLF              CLF / C_annual for altura_campana.

    RAH              Ratio of mean cross-power across ATM_DRIVERS to
                     mean cross-power across HYD_DRIVERS, both at fcouple.

Usage
-----
python 03_cross_spectral_analysis.py \
    --stack data/ndvi_clip.tif \
    --dates data/ndvi_dates.csv \
    --env data/environmental_data.csv \
    --archetypes data/archetype_pixels.csv \
    --output-dir results \
    [--n-surrogates 10000]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.append(str(Path(__file__).parent))
from _gmm_filter import filter_series


INVALID = -9999.0

# All variables for which cross-spectra are computed and saved.
ENV_VARIABLES = [
    "t2m_mm5", "d2m_mm5", "tp_mm5", "RH_mm5", "VPD_mm5",
    "altura_campana_mm5", "altura_escobar_mm5",
]

# Driver grouping used for CRF metric computation, following the manuscript
# (Table 1 / §Methods): "atmospheric variables, including T and VPD, and
# hydrologic variables including TP and hydrometric data".
# Relative humidity and dew point are computed for the cross-spectral output
# (Figures) but are not classified into either group and hence do not enter
# the CRF metric definitions.
ATM_DRIVERS = ["t2m_mm5", "VPD_mm5"]
HYD_DRIVERS = ["tp_mm5", "altura_campana_mm5", "altura_escobar_mm5"]
CRF_DRIVERS = ATM_DRIVERS + HYD_DRIVERS

# Reference low-frequency driver for CLF and HLF (upstream river height).
HYD_DRIVER_MAIN = "altura_campana_mm5"

# Frequency-band edges (cycles per year), per manuscript.
LF_MAX = 1.0             # low-frequency band: f < 1
ANNUAL_LOW = 0.9         # annual band: 0.9 <= f <= 1.2
ANNUAL_HIGH = 1.2


# ---------------------------------------------------------------------------
# NDVI series preparation
# ---------------------------------------------------------------------------

def clean_pixel_series(t_days, ndvi_pixel):
    """Filter one pixel's NDVI series via GMM. Returns (t_days_kept, ndvi_kept)."""
    valid = ndvi_pixel > 0
    if valid.sum() < 30:
        return t_days[valid], ndvi_pixel[valid]

    t_years = t_days[valid] / 365.25
    values = ndvi_pixel[valid].astype(float)
    keep = filter_series(t_years, values)
    return t_days[valid][keep], values[keep]


def align_to_daily_grid(t_days_ndvi, ndvi_values, t_days_env):
    """Place NDVI on the environmental daily grid; INVALID marks missing days."""
    aligned = np.full(t_days_env.shape, INVALID, dtype=float)
    for t, v in zip(t_days_ndvi, ndvi_values):
        mask = t_days_env == t
        if mask.any():
            aligned[mask] = v
    return aligned


# ---------------------------------------------------------------------------
# Cross-spectral computation
# ---------------------------------------------------------------------------

def cross_covariance(x, y, invalid=INVALID):
    """Cross-covariance across all lags in [-N//2, N//2], ignoring invalid entries."""
    n = len(x)
    half = n // 2
    lags = np.arange(-half, half + 1)
    covs = np.empty(lags.shape, dtype=float)

    for i, lag in enumerate(lags):
        if lag < 0:
            xi, yi = x[:lag], y[-lag:]
        elif lag > 0:
            xi, yi = x[lag:], y[:-lag]
        else:
            xi, yi = x, y
        mask = (xi != invalid) & (yi != invalid)
        xv, yv = xi[mask], yi[mask]
        covs[i] = (np.mean((xv - xv.mean()) * (yv - yv.mean()))
                   if len(xv) > 1 else np.nan)

    return lags, covs


def cross_spectrum(covs, dt_days, n_freq=50):
    """FFT of cross-covariance. Returns (freqs [cyc/yr], power [normalised], phase [rad])."""
    n = len(covs)
    freqs = np.fft.fftfreq(n, dt_days / 365.25)
    fx = np.fft.fft(covs)
    power = np.hypot(fx.real, fx.imag)[1:n // 2][:n_freq]
    phase = np.angle(fx)[1:n // 2][:n_freq]
    freqs = freqs[1:n // 2][:n_freq]
    power = power / power.sum()
    return freqs, power, phase


def surrogate_ci(covs, n_freq, n_surrogates, rng, quantiles=(0.025, 0.975)):
    """Monte Carlo CI for normalised cross-power under a Gaussian null."""
    n = len(covs)
    std = np.nanstd(covs)
    surrogates = np.empty((n_freq, n_surrogates), dtype=float)
    for i in range(n_surrogates):
        rs = rng.normal(0, std, size=n)
        fx = np.fft.fft(rs)
        pw = np.hypot(fx.real, fx.imag)[1:n // 2][:n_freq]
        surrogates[:, i] = pw / pw.sum()
    return np.quantile(surrogates, quantiles, axis=1)


def compute_pixel_variable(t_days_env, ndvi_daily, env_values,
                            n_freq, n_surrogates, rng):
    """Full cross-spectral pipeline for one (pixel, variable) pair."""
    lags, covs = cross_covariance(ndvi_daily, env_values)
    if np.isnan(covs).any():
        covs = pd.Series(covs).interpolate(limit_direction="both").to_numpy()
    dt_days = float(lags[1] - lags[0])
    freqs, power, phase = cross_spectrum(covs, dt_days, n_freq=n_freq)
    ic_low, ic_high = surrogate_ci(covs, n_freq=n_freq,
                                    n_surrogates=n_surrogates, rng=rng)
    return pd.DataFrame({
        "frequency_cyc_per_year": freqs,
        "cross_power": power,
        "cross_phase_rad": phase,
        "ci_low_95": ic_low,
        "ci_high_95": ic_high,
    })


# ---------------------------------------------------------------------------
# Archetype aggregation
# ---------------------------------------------------------------------------

def circular_mean(angles):
    """Circular mean over the last axis, in radians."""
    return np.angle(np.mean(np.exp(1j * np.asarray(angles)), axis=0))


def aggregate_pixels(pixel_dfs):
    """Combine per-pixel spectra of one archetype into a single archetype spectrum.

    Power averaged arithmetically; phase averaged circularly.
    """
    if len(pixel_dfs) == 1:
        return pixel_dfs[0].copy()

    freqs = pixel_dfs[0]["frequency_cyc_per_year"].to_numpy()
    for df in pixel_dfs[1:]:
        if not np.allclose(df["frequency_cyc_per_year"].to_numpy(), freqs):
            raise ValueError("Frequency grids differ across pixels.")

    powers = np.array([df["cross_power"].to_numpy() for df in pixel_dfs])
    phases = np.array([df["cross_phase_rad"].to_numpy() for df in pixel_dfs])
    ic_low = np.array([df["ci_low_95"].to_numpy() for df in pixel_dfs])
    ic_high = np.array([df["ci_high_95"].to_numpy() for df in pixel_dfs])

    return pd.DataFrame({
        "frequency_cyc_per_year": freqs,
        "cross_power": powers.mean(axis=0),
        "cross_phase_rad": circular_mean(phases),
        "ci_low_95": ic_low.mean(axis=0),
        "ci_high_95": ic_high.mean(axis=0),
    })


# ---------------------------------------------------------------------------
# CRF metrics
#
# Definitions follow Table 1 and §Methods of the manuscript:
#
#   fcouple  Frequency at which cross-power with the dominant driver is
#            maximum among frequencies where cross-power exceeds the 95%
#            Monte Carlo confidence interval (i.e., significant coherence).
#   CPmax    Cross-power at fcouple for the dominant driver.
#   τresp    Phase lag in days at fcouple:  τ = φ / (2π · fcouple) · 365
#   sign(φ)  Sign of the cross-phase at fcouple.
#   CLF      Total cross-power integrated over f < 1 cyc/yr in the
#            NDVI–upstream river height cross-spectrum.
#   HLF      Ratio CLF / C_annual for upstream river height, where the
#            annual band is 0.9 ≤ f ≤ 1.2.
#   RAH      Ratio of (mean cross-power across atmospheric drivers) to
#            (mean cross-power across hydrological drivers), both
#            evaluated at fcouple.
#
# The dominant driver is the environmental variable with the highest
# cross-power across all drivers × frequencies showing significant
# coherence.
# ---------------------------------------------------------------------------

def band_integrated_power(spec, f_min=None, f_max=None, f_max_inclusive=True):
    """Sum of normalised cross-power in a frequency band.

    Bounds are inclusive by default. Set ``f_max_inclusive=False`` to use
    a strict upper bound, e.g. for the low-frequency band ``f < 1``.
    """
    f = spec["frequency_cyc_per_year"].to_numpy()
    mask = np.ones_like(f, dtype=bool)
    if f_min is not None:
        mask &= f >= f_min
    if f_max is not None:
        mask &= (f <= f_max) if f_max_inclusive else (f < f_max)
    return float(spec["cross_power"].to_numpy()[mask].sum())


def find_dominant_coupling(archetype_spectra, drivers):
    """Find (dominant_driver, fcouple_index) via manuscript definition.

    For each driver in ``drivers``, considers only frequencies where the
    observed cross-power exceeds the upper 95% CI (significant coherence).
    Returns the (driver, index) pair whose cross-power is largest among
    these; ``(None, None)`` if no driver shows any significant coherence.
    """
    best_driver, best_idx, best_power = None, None, -np.inf
    for driver in drivers:
        spec = archetype_spectra[driver]
        power = spec["cross_power"].to_numpy()
        ci_high = spec["ci_high_95"].to_numpy()
        significant = power > ci_high
        if not significant.any():
            continue
        candidate_power = np.where(significant, power, -np.inf)
        idx = int(np.argmax(candidate_power))
        if power[idx] > best_power:
            best_driver, best_idx, best_power = driver, idx, float(power[idx])
    return best_driver, best_idx


def power_at_index(spec, idx):
    """Cross-power at a given frequency-grid index."""
    return float(spec["cross_power"].iloc[idx])


def crf_metrics_for_archetype(archetype_spectra):
    """Compute Table 2 metrics for one archetype from its per-variable spectra.

    Parameters
    ----------
    archetype_spectra : dict[str, pd.DataFrame]
        Aggregated cross-spectral DataFrame per environmental variable.

    Returns
    -------
    dict
        dominant_driver, fcouple_cyc_per_year, CP_max, tau_resp_days,
        sign_phi, C_LF, HLF, R_AH. If no driver shows any significant
        coherence, all frequency-domain metrics are NaN.
    """
    # 1. Dominant driver, fcouple, CP_max, tau_resp, sign(phi).
    dominant, idx = find_dominant_coupling(archetype_spectra, CRF_DRIVERS)
    if dominant is None:
        fcouple = CP_max = tau_resp = np.nan
        sign_phi = 0
    else:
        dom_spec = archetype_spectra[dominant]
        f = float(dom_spec["frequency_cyc_per_year"].iloc[idx])
        phi = float(dom_spec["cross_phase_rad"].iloc[idx])
        p = float(dom_spec["cross_power"].iloc[idx])
        fcouple = f
        CP_max = p
        tau_resp = phi / (2 * np.pi * f) * 365.25
        sign_phi = int(np.sign(phi))

    # 2. CLF and HLF on upstream river height (dominant low-frequency driver).
    hyd_spec = archetype_spectra[HYD_DRIVER_MAIN]
    C_LF = band_integrated_power(hyd_spec, f_max=LF_MAX, f_max_inclusive=False)
    C_annual = band_integrated_power(hyd_spec, f_min=ANNUAL_LOW, f_max=ANNUAL_HIGH)
    HLF = C_LF / C_annual if C_annual > 0 else np.nan

    # 3. RAH at fcouple: mean atmospheric power / mean hydrological power.
    if dominant is None:
        R_AH = np.nan
    else:
        p_atm = np.mean([power_at_index(archetype_spectra[v], idx)
                         for v in ATM_DRIVERS])
        p_hyd = np.mean([power_at_index(archetype_spectra[v], idx)
                         for v in HYD_DRIVERS])
        R_AH = float(p_atm / p_hyd) if p_hyd > 0 else np.nan

    return {
        "dominant_driver": dominant if dominant is not None else "",
        "fcouple_cyc_per_year": fcouple,
        "CP_max": CP_max,
        "tau_resp_days": tau_resp,
        "sign_phi": sign_phi,
        "C_LF": C_LF,
        "HLF": HLF,
        "R_AH": R_AH,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--stack", type=Path, required=True)
    parser.add_argument("--dates", type=Path, required=True)
    parser.add_argument("--env", type=Path, required=True,
                        help="Environmental data CSV with a 'date' column and "
                             "the columns listed in ENV_VARIABLES.")
    parser.add_argument("--archetypes", type=Path, required=True,
                        help="CSV with columns 'archetype', 'row', 'col'.")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Root output directory. Cross-spectral CSVs go "
                             "into <output-dir>/cross_spectra/; CRF metrics go "
                             "into <output-dir>/crf_metrics_table2.csv.")
    parser.add_argument("--n-surrogates", type=int, default=10000)
    parser.add_argument("--n-freq", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    spectra_dir = args.output_dir / "cross_spectra"
    spectra_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    ndvi_dates = pd.to_datetime(pd.read_csv(args.dates)["fecha"]).dt.date
    with rasterio.open(args.stack) as src:
        stack = src.read()
    origin = pd.Timestamp(ndvi_dates.iloc[0].year, 1, 1).date()
    t_days_ndvi = np.array([(d - origin).days for d in ndvi_dates])

    env = pd.read_csv(args.env, parse_dates=["date"])
    env["date"] = env["date"].dt.date
    t_days_env = np.array([(d - origin).days for d in env["date"]])
    missing_vars = [v for v in ENV_VARIABLES if v not in env.columns]
    if missing_vars:
        raise ValueError(f"Missing environmental columns: {missing_vars}")

    arch = pd.read_csv(args.archetypes)

    # 1. Per-pixel cross-spectra
    pixel_spectra = {}  # (archetype, var) -> list of DataFrames
    for _, arow in arch.iterrows():
        archetype = int(arow["archetype"])
        row, col = int(arow["row"]), int(arow["col"])
        pid = f"AT{archetype}_r{row}_c{col}"
        print(f"\nProcessing {pid} ...")

        pixel_series = stack[:, row, col].astype(float)
        t_kept, ndvi_kept = clean_pixel_series(t_days_ndvi, pixel_series)
        ndvi_daily = align_to_daily_grid(t_kept, ndvi_kept, t_days_env)

        for var in ENV_VARIABLES:
            env_values = env[var].to_numpy()
            env_values = np.where(np.isnan(env_values), INVALID, env_values)
            df_out = compute_pixel_variable(
                t_days_env, ndvi_daily, env_values,
                n_freq=args.n_freq, n_surrogates=args.n_surrogates, rng=rng,
            )
            out_path = spectra_dir / f"{pid}__{var}.csv"
            df_out.to_csv(out_path, index=False)
            print(f"  wrote {out_path.name}")
            pixel_spectra.setdefault((archetype, var), []).append(df_out)

    # 2. Per-archetype aggregated spectra
    print("\nAggregating spectra per archetype ...")
    archetype_spectra = {}  # archetype -> {var: DataFrame}
    for (archetype, var), pixel_dfs in pixel_spectra.items():
        agg = aggregate_pixels(pixel_dfs)
        out_path = spectra_dir / f"AT{archetype}__{var}.csv"
        agg.to_csv(out_path, index=False)
        archetype_spectra.setdefault(archetype, {})[var] = agg

    # 3. CRF metrics per archetype (Table 2)
    print("\nComputing CRF metrics ...")
    metrics_rows = []
    for archetype in sorted(archetype_spectra):
        m = crf_metrics_for_archetype(archetype_spectra[archetype])
        m["archetype"] = archetype
        metrics_rows.append(m)

    metrics_df = pd.DataFrame(metrics_rows).set_index("archetype")
    metrics_df = metrics_df[
        ["dominant_driver", "fcouple_cyc_per_year", "CP_max",
         "tau_resp_days", "sign_phi", "C_LF", "R_AH", "HLF"]
    ]
    metrics_path = args.output_dir / "crf_metrics_table2.csv"
    metrics_df.to_csv(metrics_path)
    print(f"\nWrote {metrics_path}")
    print("\nTable 2 (CRF metrics):")
    print(metrics_df.to_string())


if __name__ == "__main__":
    main()
