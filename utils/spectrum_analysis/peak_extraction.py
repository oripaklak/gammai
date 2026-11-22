"""Gamma photopeak extraction.

Two interchangeable versions are provided:

* ``extract_gamma_peaks``          - Anscombe + Savitzky-Golay + scipy ``find_peaks``
                                     (the previously active version, same parameters).
* ``extract_gamma_peaks_smoothed`` - Mariscotti smoothed second difference with
                                     ``smoothing_iterations`` boxcar passes, followed by
                                     background-subtracted Gaussian fits
                                     (Fearn et al., 2022).

Both return a dict containing at least ``indices``, ``energies`` and ``counts``.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, savgol_filter

from .calibration import compute_energies, resolve_calibration

FWHM_PER_SIGMA = 2.0 * np.sqrt(2.0 * np.log(2.0))  # 2.3548


def gaussian(x, a, mu, sigma):
    """Standard Gaussian peak function."""
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


def _x_axis(calib_coeffs, bounds_path, num_channels):
    coeffs = resolve_calibration(calib_coeffs, bounds_path)
    if coeffs is None:
        return np.arange(num_channels), False
    return compute_energies(coeffs, num_channels), True


# ---------------------------------------------------------------------------
# Version 1: Savitzky-Golay + find_peaks (parameters unchanged)
# ---------------------------------------------------------------------------
def extract_gamma_peaks(
    spectrum,
    calib_coeffs=None,
    min_prominence=10.0,
    min_distance=50,
    window_len=21,
    bounds_path=None,
):
    """Extracts photopeaks with index refinement to ensure the raw maximum count
    is recorded.

    ``min_prominence`` is measured in Anscombe units (~ standard deviations of
    Poisson noise), not in raw counts.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    x_axis, _ = _x_axis(calib_coeffs, bounds_path, L)

    # Anscombe transform - stabilise Poisson variance so noise has uniform
    # scale at low and high energy.
    anscombe = 2.0 * np.sqrt(np.maximum(spectrum, 0) + 0.375)

    window_len = int(min(window_len, L if L % 2 == 1 else L - 1))
    smoothed = savgol_filter(anscombe, window_length=window_len, polyorder=3)
    smoothed = np.maximum(smoothed, 0)

    cand_idx, properties = find_peaks(
        smoothed,
        prominence=min_prominence,
        distance=min_distance,
    )

    # Refine to the raw-count maximum within +-2 channels.
    raw = np.maximum(spectrum, 0.0)
    refined_idx = []
    for idx in cand_idx:
        win_start = max(0, idx - 2)
        win_end = min(L, idx + 3)
        refined_idx.append(win_start + int(np.argmax(raw[win_start:win_end])))

    peaks_idx = np.array(refined_idx, dtype=int)

    return {
        "indices": peaks_idx,
        "energies": np.asarray(x_axis)[peaks_idx] if len(peaks_idx) else np.array([]),
        "counts": raw[peaks_idx] if len(peaks_idx) else np.array([]),
        "prominences": properties["prominences"],
    }


# ---------------------------------------------------------------------------
# Version 2: Mariscotti smoothed second difference + Gaussian fits
# ---------------------------------------------------------------------------
def _mariscotti_kernel(fwhm, smoothing_iterations):
    """Second-difference kernel convolved ``z`` times with a boxcar of width
    w = 2m + 1 ~ 0.65 * FWHM (odd), so the result stays centred."""
    w = max(1, int(round(0.65 * fwhm)))
    if w % 2 == 0:
        w += 1
    K = np.ones(1)
    for _ in range(max(0, int(smoothing_iterations))):
        K = np.convolve(K, np.ones(w))
    return np.convolve(np.array([1.0, -2.0, 1.0]), K)


def _adjusted_r2(y, y_pred, n_params):
    n = len(y)
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    if ss_tot <= 0 or (n - n_params - 1) <= 0:
        return 0.0
    r2 = 1.0 - ss_res / ss_tot
    return 1.0 - (1.0 - r2) * (n - 1.0) / (n - n_params - 1.0)


def extract_gamma_peaks_smoothed(
    spectrum,
    calib_coeffs=None,
    fwhm=10.0,
    confidence_factor=3.5,
    smoothing_iterations=5,
    min_distance=20,
    min_energy=0.0,
    bounds_path=None,
):
    """Extracts photopeaks using Mariscotti's smoothed second-difference
    algorithm and Gaussian curve fitting, based on Fearn et al. (2022).

    Args:
        fwhm: Estimated FWHM in channels (sets the smoothing width and fit window).
        confidence_factor: f in |S_bar| > f * F_bar (significance in sigma).
        smoothing_iterations: z, number of boxcar smoothing passes.
        min_distance: Minimum separation between candidates (channels).
        min_energy: Discriminator; candidates below this energy (keV, or channel
                    if uncalibrated) are dropped.

    Returns dict with ``indices``, ``energies``, ``counts`` (raw height),
    ``net_areas`` (Gaussian area), ``r2_adjusted``, ``fwhm`` (channels),
    ``significance`` (|S|/F) and the full ``s_bar`` / ``f_bar`` arrays.
    """
    spectrum = np.asarray(spectrum, dtype=float)
    spectrum = np.maximum(spectrum, 0.0)
    L = len(spectrum)
    channels = np.arange(L)
    x_axis, _ = _x_axis(calib_coeffs, bounds_path, L)

    # 1. Smoothed second difference S_bar and its standard deviation F_bar.
    #    C sums to zero, so constant and linear backgrounds give S_bar = 0.
    C = _mariscotti_kernel(fwhm, smoothing_iterations)
    S_bar = np.convolve(spectrum, C, mode="same")
    F_bar = np.sqrt(np.maximum(np.convolve(spectrum, C**2, mode="same"), 0.0))
    significance = np.zeros(L)
    nz = F_bar > 0
    significance[nz] = -S_bar[nz] / F_bar[nz]

    # 2. Candidates: S_bar < 0, |S_bar| > f * F_bar, and a local minimum of S_bar.
    cond = (S_bar < 0) & (significance > confidence_factor)
    pad = max(1, len(C) // 2)  # edges are distorted by zero padding
    local_min = np.zeros(L, dtype=bool)
    if L > 2 * pad:
        mid = S_bar[pad : L - pad]
        local_min[pad : L - pad] = (mid <= S_bar[pad - 1 : L - pad - 1]) & (
            mid <= S_bar[pad + 1 : L - pad + 1]
        )
    cand_idx = np.where(cond & local_min)[0]

    if min_energy > 0.0:
        cand_idx = cand_idx[np.asarray(x_axis)[cand_idx] >= min_energy]

    # Enforce min_distance, keeping the more significant candidate.
    filtered_idx = []
    for idx in cand_idx:
        if not filtered_idx or (idx - filtered_idx[-1]) >= min_distance:
            filtered_idx.append(int(idx))
        elif significance[idx] > significance[filtered_idx[-1]]:
            filtered_idx[-1] = int(idx)

    # 3. Linear background subtraction + Gaussian fit around every candidate.
    half_fit_win = max(5, int(round(1.5 * fwhm)))
    bg_n = 10  # channels before/after the fit window used for background
    sigma_guess = max(1.0, fwhm / FWHM_PER_SIGMA)

    results = []
    for idx in filtered_idx:
        win_start = max(bg_n, idx - half_fit_win)
        win_end = min(L - bg_n, idx + half_fit_win + 1)
        if win_end - win_start < 5:
            continue

        fit_channels = channels[win_start:win_end].astype(float)
        raw_sub = spectrum[win_start:win_end]
        bg_pre = float(np.mean(spectrum[win_start - bg_n : win_start]))
        bg_post = float(np.mean(spectrum[win_end : win_end + bg_n]))
        bg_line = np.linspace(bg_pre, bg_post, len(fit_channels))
        net = raw_sub - bg_line  # not clipped: clipping biases the fit upwards
        weights = np.sqrt(np.maximum(raw_sub, 1.0))

        amp_guess = max(float(net[idx - win_start]), float(np.max(net)), 1e-3)
        record = None
        try:
            popt, _ = curve_fit(
                gaussian,
                fit_channels,
                net,
                p0=[amp_guess, float(idx), sigma_guess],
                sigma=weights,
                bounds=([0.0, win_start, 0.3], [np.inf, win_end - 1, float(win_end - win_start)]),
                maxfev=2000,
            )
            fit_amp, fit_mean, fit_sigma = popt
            # Reject fits that wandered off to a neighbouring structure.
            if abs(fit_mean - idx) <= max(2.0, 0.75 * fwhm) and fit_amp > 0:
                record = {
                    "index": int(round(fit_mean)),
                    "energy": float(np.interp(fit_mean, channels, x_axis)),
                    "net_area": float(fit_amp * abs(fit_sigma) * np.sqrt(2 * np.pi)),
                    "r2_adjusted": _adjusted_r2(net, gaussian(fit_channels, *popt), 3),
                    "fwhm": float(FWHM_PER_SIGMA * abs(fit_sigma)),
                }
        except (RuntimeError, ValueError):
            pass

        if record is None:  # fall back to the discrete candidate channel
            record = {
                "index": idx,
                "energy": float(x_axis[idx]),
                "net_area": float(max(np.sum(net), 0.0)),
                "r2_adjusted": 0.0,
                "fwhm": float(fwhm),
            }
        record["counts"] = float(spectrum[record["index"]])
        record["significance"] = float(significance[idx])
        results.append(record)

    # Two candidates can converge on the same peak: keep the larger one.
    dedup = {}
    for r in results:
        key = r["index"]
        if key not in dedup or r["net_area"] > dedup[key]["net_area"]:
            dedup[key] = r
    results = [dedup[k] for k in sorted(dedup)]

    def col(name, dtype=float):
        return np.array([r[name] for r in results], dtype=dtype)

    return {
        "indices": col("index", int),
        "energies": col("energy"),
        "counts": col("counts"),
        "net_areas": col("net_area"),
        "r2_adjusted": col("r2_adjusted"),
        "fwhm": col("fwhm"),
        "significance": col("significance"),
        "s_bar": S_bar,
        "f_bar": F_bar,
    }


PEAK_EXTRACTORS = {
    "savgol": extract_gamma_peaks,
    "smoothed": extract_gamma_peaks_smoothed,
}


def get_peak_extractor(method="savgol"):
    """Returns the extraction function for ``method`` ('savgol' or 'smoothed')."""
    try:
        return PEAK_EXTRACTORS[method]
    except KeyError as exc:
        raise ValueError(
            f"Unknown peak method '{method}'. Choose one of {sorted(PEAK_EXTRACTORS)}"
        ) from exc
