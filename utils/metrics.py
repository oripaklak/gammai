import argparse
import os
import sys
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.spectrum_analysis import (  # noqa: E402
    annotate_secondary_peaks,
    compute_energies,
    get_peak_extractor,
    identify_isotope_lines,
    load_isotope_dict,
    load_peaks,
    make_efficiency,
    resolve_calibration,
)

DEFAULT_NUDAT_PATH = PROJECT_ROOT / "data" / "nudat_gamma.json"


def calculate_fid(real_data, gen_data, eps=1e-6, n_components=128):
    """Computes the Fréchet Distance between two 1D distributions using PCA.

    Calculates the 1D equivalent of FID directly on spectrum data reduced via
    PCA.
    """
    pca = PCA(n_components=n_components)

    # Fit PCA strictly on real data, then project both real and gen spectra
    real_data = pca.fit_transform(real_data)
    gen_data = pca.transform(gen_data)

    mu1 = np.mean(real_data, axis=0)
    sigma1 = np.cov(real_data, rowvar=False)

    mu2 = np.mean(gen_data, axis=0)
    sigma2 = np.cov(gen_data, rowvar=False)

    diff = mu1 - mu2

    # Calculate square root of product of covariances
    try:
        covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    except TypeError:  # SciPy >= 1.16 removed the ``disp`` argument
        covmean = linalg.sqrtm(sigma1.dot(sigma2))

    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        covmean = covmean.real

    fd = (
        diff.dot(diff)
        + np.trace(sigma1)
        + np.trace(sigma2)
        - 2 * np.trace(covmean)
    )
    return float(fd)


def calculate_kid(real_data, gen_data, degree=3, coef0=1):
    """Computes Unbiased Maximum Mean Discrepancy (MMD) using a polynomial
    kernel."""
    gen_data = np.squeeze(gen_data)

    gamma = 1.0 / real_data.shape[1]

    K_XX = (gamma * (real_data @ real_data.T) + coef0) ** degree
    K_YY = (gamma * (gen_data @ gen_data.T) + coef0) ** degree
    K_XY = (gamma * (real_data @ gen_data.T) + coef0) ** degree

    m = real_data.shape[0]
    n = gen_data.shape[0]

    mmd_xx = (np.sum(K_XX) - np.trace(K_XX)) / (m * (m - 1))
    mmd_yy = (np.sum(K_YY) - np.trace(K_YY)) / (n * (n - 1))
    mmd_xy = np.sum(K_XY) / (m * n)

    kid_equivalent = mmd_xx + mmd_yy - 2 * mmd_xy
    return float(kid_equivalent)


def calculate_ndb(real_data, gen_data, n_clusters=50, alpha=0.05, random_state=42):
    """Computes Number of Statistically-Different Bins (NDB) for 1D spectra."""
    X = np.atleast_2d(real_data)
    Y = np.atleast_2d(gen_data)

    m = X.shape[0]
    n = Y.shape[0]

    kmeans = KMeans(
        n_clusters=n_clusters, random_state=random_state, n_init="auto"
    )
    kmeans.fit(X)

    real_labels = kmeans.predict(X)
    gen_labels = kmeans.predict(Y)

    real_counts = np.bincount(real_labels, minlength=n_clusters)
    gen_counts = np.bincount(gen_labels, minlength=n_clusters)

    ndb_score = 0
    bin_results = []

    for i in range(n_clusters):
        count_real = real_counts[i]
        count_gen = gen_counts[i]

        p_p = count_real / m
        p_q = count_gen / n

        P_pooled = (count_real + count_gen) / (m + n)

        if P_pooled == 0 or P_pooled == 1:
            p_val = 1.0
        else:
            se = np.sqrt(P_pooled * (1 - P_pooled) * (1 / m + 1 / n))

            if se == 0:
                p_val = 1.0
            else:
                z = (p_p - p_q) / se
                p_val = 2.0 * norm.cdf(-np.abs(z))

        is_different = p_val < alpha
        if is_different:
            ndb_score += 1

        bin_results.append({
            "bin": i,
            "real_count": count_real,
            "gen_count": count_gen,
            "p_value": p_val,
            "significant_diff": is_different,
        })

    return {
        "ndb_score": ndb_score,
        "max_bins": n_clusters,
        "bin_details": bin_results,
    }


def calculate_f_mem(gen_data, real_data, k=1 / 3):
    """Calculates the number and percentage of memorized generated samples."""
    nn = NearestNeighbors(n_neighbors=2, metric="euclidean")
    nn.fit(real_data)

    distances, _ = nn.kneighbors(gen_data)

    d1 = distances[:, 0]
    d2 = distances[:, 1]

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(d2 == 0, 0.0, d1 / d2)

    is_memorized = ratios < k

    f_mem_percentage = float(np.mean(is_memorized)) * 100.0

    min_d1, max_d1 = float(np.min(d1)), float(np.max(d1))
    min_d2, max_d2 = float(np.min(d2)), float(np.max(d2))
    min_ratio, max_ratio = float(np.min(ratios)), float(np.max(ratios))

    print("\n   [F_MEM Distance Stats]")
    print(
        f"   -> 1st Nearest Neighbor (d1) | Lowest: {min_d1:8.2f} | Max: {max_d1:8.2f}"
    )
    print(
        f"   -> 2nd Nearest Neighbor (d2) | Lowest: {min_d2:8.2f} | Max: {max_d2:8.2f}"
    )
    print(
        f"   -> Ratio (d1/d2)             | Lowest: {min_ratio:8.4f} | Max: {max_ratio:8.4f}"
    )

    return f_mem_percentage

# ---------------------------------------------------------------------------
# Peak / isotope identification metrics
# ---------------------------------------------------------------------------
DEFAULT_PEAK_KWARGS = {
    "savgol": {"min_prominence": 3.5, "min_distance": 20, "window_len": 13},
    "smoothed": {"fwhm": 8.0, "confidence_factor": 3.5, "smoothing_iterations": 5, "min_distance": 20},
}
_NUDAT_CACHE = {}


def _load_nudat(nudat_path):
    key = str(nudat_path)
    if key not in _NUDAT_CACHE:
        _NUDAT_CACHE[key] = load_isotope_dict(nudat_path)
    return _NUDAT_CACHE[key]


def passed_intensity_check(report_entry, accept_single_line=False):
    """True if the intensity check verified the isotope: ratios consistent AND
    no expected line missing. Single-line isotopes cannot be verified."""
    verdict = report_entry.get("verdict", "")
    if verdict.startswith("single line"):
        return accept_single_line and "missing" not in verdict
    return verdict.startswith("consistent") and "missing" not in verdict


def _supported_secondary_energies(notes):
    """Peaks with a well-supported physical explanation ("[supported]", never
    "possible" or "statistical fluctuation")."""
    out = set()
    for e_str, texts in notes.items():
        if any("[supported]" in t and "Statistical" not in t and not t.startswith("Assigned to") for t in texts):
            out.add(round(float(e_str), 2))
    return out


def _line_completeness(isotopes, nudat_db, energies, offset, energy_tol, min_energy, e_max,
                       min_line_intensity, efficiency, resolve_kev=None):
    """For each isotope: take its WEAKEST detected line; every line of that isotope
    that is STRONGER should be present too. Each missing stronger line lowers the rate.

    Strength = NuDat intensity I (efficiency=None, no detector model needed) or
    I * eps(E) when an efficiency is given (then a strong line at an energy where
    the detector is insensitive is not demanded).
    A stronger line that lies closer to another detected peak than the extractor can
    resolve (``resolve_kev(E)``) is "unresolved", not missing, and is left out.
    Returns {iso: {"expected": n, "found": n, "missing": [...], "anchor_keV": E}}.
    """
    eps = make_efficiency(efficiency) if efficiency is not None else None
    out = {}
    for iso in isotopes:
        lines = []
        for ln in nudat_db.get(iso, []):
            e, i = ln.get("energy"), ln.get("intensity")
            if e is None or i is None:
                continue
            e, i = float(e), float(i)
            if i < min_line_intensity or not (min_energy <= e <= e_max):
                continue
            strength = i * float(eps(e)) if eps is not None else i
            d = min((abs(o - (e + offset)) for o in energies), default=np.inf)
            found = d <= energy_tol
            unresolved = (not found) and resolve_kev is not None and d < resolve_kev(e)
            if not unresolved:
                lines.append((e, i, strength, found))
        detected = [ln for ln in lines if ln[3]]
        if not detected:
            continue
        anchor = min(detected, key=lambda ln: ln[2])
        stronger = [ln for ln in lines if ln[2] > anchor[2]]
        missing = [ln for ln in stronger if not ln[3]]
        out[iso] = {
            "anchor_keV": round(anchor[0], 2),
            "anchor_intensity_pct": anchor[1],
            "expected": len(stronger),
            "found": len(stronger) - len(missing),
            "missing": [{"energy_keV": round(e, 2), "intensity_pct": i} for e, i, _, _ in missing],
        }
    return out


def _analyze_spectrum(counts, coeffs, nudat_db, extractor, peak_kwargs, cfg):
    """Every identification statistic for ONE spectrum (raw counts, raw keV coefficients)."""
    peaks = extractor(counts, calib_coeffs=coeffs, **peak_kwargs)
    records = load_peaks(peaks).get(1, [])
    energies = [p["energy"] for p in records]
    counted = [e for e in energies if e >= cfg["min_energy"]]  # LLD / X-ray region excluded
    empty = {"n_peaks": len(counted), "all": {"n_id": 0, "isotopes": []}, "verified": {"n_id": 0, "isotopes": []},
             "completeness": {}}
    if not counted:
        return empty

    ident = identify_isotope_lines(
        energies, nudat_db, intensity_threshold=cfg["intensity_threshold"], energy_tol=cfg["energy_tol"],
        min_energy=cfg["min_energy"], require_all=cfg["require_all"], spectrum=counts, coeffs=coeffs,
        check_intensities=True, efficiency=cfg["efficiency"], rel_sys_unc=cfg["rel_sys_unc"],
        intensity_check_min_line=cfg["min_line_intensity"], exclusive_assignment=cfg["exclusive_assignment"],
        decay_time_s=cfg["decay_time_s"], typical_delay_s=cfg["typical_delay_s"],
        weak_line_floor=cfg["weak_line_floor"],
    )
    isotope_lines, report, offset = ident["isotope_lines"], ident["intensity_report"] or {}, ident["calib_offset"]
    if not isotope_lines:
        return empty
    all_isos = set(isotope_lines)
    verified = {iso for iso in all_isos if passed_intensity_check(report.get(iso, {}), cfg["accept_single_line"])}

    result = {"n_peaks": len(counted), "intensity_report": report}
    for name, accepted in (("all", all_isos), ("verified", verified)):
        iso_peaks = {round(m["obs_energy"], 2) for iso in accepted for m in isotope_lines[iso]}
        sec_peaks = set()
        if cfg["count_secondary"] and accepted:
            notes, _, _ = annotate_secondary_peaks(
                records, isotope_lines, nudat_db=nudat_db, spectrum=counts, coeffs=coeffs,
                energy_tol=cfg["energy_tol"], doubtful_isotopes=all_isos - accepted,
            )
            sec_peaks = _supported_secondary_energies(notes) - iso_peaks
        n_iso = sum(1 for e in counted if round(e, 2) in iso_peaks)
        n_sec = sum(1 for e in counted if round(e, 2) in sec_peaks)
        result[name] = {"n_id": n_iso + n_sec, "n_iso": n_iso, "n_sec": n_sec, "isotopes": sorted(accepted)}

    x_axis = compute_energies(coeffs, len(counts))
    e_max = float(x_axis[-1]) - 5.0
    min_dist_ch = float(peak_kwargs.get("min_distance", 0))
    slope = np.gradient(x_axis)

    def resolve_kev(e):  # closest separation the extractor can still report as two peaks
        ch = int(np.clip(np.searchsorted(x_axis, e), 0, len(x_axis) - 1))
        return max(min_dist_ch * slope[ch], 2.0 * cfg["energy_tol"])

    result["completeness"] = _line_completeness(
        sorted(all_isos), nudat_db, energies, offset, cfg["energy_tol"], cfg["min_energy"], e_max,
        cfg["min_line_intensity"], cfg["completeness_efficiency"], resolve_kev=resolve_kev,
    )
    return result


def calculate_identification_metrics(
    gen_data,
    gen_coeffs,
    max_val=None,
    bounds_path=None,
    nudat_path=DEFAULT_NUDAT_PATH,
    method="savgol",
    peak_kwargs=None,
    intensity_threshold=10.0,
    energy_tol=1.5,
    min_energy=40.0,
    require_all=True,
    count_secondary=True,
    accept_single_line=False,
    min_line_intensity=1.0,
    efficiency=None,
    rel_sys_unc=0.2,
    completeness_use_efficiency=False,
    exclusive_assignment=True,
    decay_time_s=None,
    typical_delay_s=86400.0,
    weak_line_floor=0.1,
    max_samples=None,
    verbose=True,
):
    """Runs peak extraction + isotope matching + intensity check ONCE per spectrum
    and returns all identification metrics (percentages):

    * ``peak_identification_rate``           - % of peaks that are lines of ANY matched isotope
    * ``verified_peak_identification_rate``  - % of peaks that are lines of isotopes that PASSED
                                               the intensity check (consistent ratios, nothing missing)
    * ``line_completeness_rate``             - for every matched isotope, % of its lines that are
                                               stronger than its weakest detected line and are present
    (+ "_isotope_lines_only" variants without secondary peaks, and pooled values).

    Rates are averaged per spectrum (spectra without peaks / without testable lines are skipped).

    Args:
        gen_data: [N, L] spectra; training space (log1p / max_val) if ``max_val`` is given,
            raw counts otherwise.
        gen_coeffs: [N, P] or [P] calibration; min-max normalised if ``bounds_path`` is given.
        count_secondary: add well-supported escape / sum / annihilation peaks of the
            accepted isotopes to the identified peaks.
        accept_single_line: count single-line isotopes (untestable) as verified.
        min_line_intensity: weakest NuDat line (%) used by the intensity check and completeness.
        efficiency: detector efficiency for the intensity check (None = generic HPGe shape).
        completeness_use_efficiency: rank lines by I * eps(E) instead of I in the completeness metric.
        exclusive_assignment: one peak -> one isotope (half-life prior, weak lines, decay chains).
        decay_time_s / typical_delay_s: sample age if known (f = 2^(-t/T1/2)), otherwise a soft
            half-life prior with this typical delay.
        weak_line_floor: weakest NuDat line (%) of an established isotope that may claim a peak.
        max_samples: evaluate only the first N spectra.
    """
    nan = float("nan")
    if gen_coeffs is None:
        if verbose:
            print("   [PeakID] No calibration coefficients -> energies unknown, skipping.")
        return {k: nan for k in ("peak_identification_rate", "verified_peak_identification_rate",
                                 "line_completeness_rate")}

    data = np.asarray(gen_data, dtype=np.float64)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    if max_samples is not None:
        data = data[:max_samples]
    counts_all = np.expm1(np.clip(data, 0.0, None) * max_val) if max_val is not None else np.clip(data, 0.0, None)

    coeffs_all = np.asarray(gen_coeffs, dtype=np.float64)
    if coeffs_all.ndim == 1:
        coeffs_all = np.repeat(coeffs_all[np.newaxis, :], len(counts_all), axis=0)
    coeffs_all = np.stack([resolve_calibration(c, bounds_path) for c in coeffs_all[: len(counts_all)]])

    cfg = dict(
        intensity_threshold=intensity_threshold, energy_tol=energy_tol, min_energy=min_energy,
        require_all=require_all, count_secondary=count_secondary, accept_single_line=accept_single_line,
        min_line_intensity=min(min_line_intensity, intensity_threshold), efficiency=efficiency,
        rel_sys_unc=rel_sys_unc, completeness_efficiency=efficiency if completeness_use_efficiency else None,
        exclusive_assignment=exclusive_assignment, decay_time_s=decay_time_s, typical_delay_s=typical_delay_s,
        weak_line_floor=weak_line_floor,
    )
    nudat_db = _load_nudat(nudat_path)
    extractor = get_peak_extractor(method)
    peak_kwargs = {**DEFAULT_PEAK_KWARGS[method], **(peak_kwargs or {})}

    stats = [_analyze_spectrum(c, k, nudat_db, extractor, peak_kwargs, cfg) for c, k in zip(counts_all, coeffs_all)]

    def mean_pct(pairs):
        vals = [100.0 * a / b for a, b in pairs if b > 0]
        return float(np.mean(vals)) if vals else 0.0

    def pooled_pct(pairs):
        a, b = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
        return 100.0 * a / b if b else 0.0

    details = {}
    for name, key in (("peak_identification_rate", "all"), ("verified_peak_identification_rate", "verified")):
        pairs = [(s[key]["n_id"], s["n_peaks"]) for s in stats]
        details[name] = mean_pct(pairs)
        details[name + "_pooled"] = pooled_pct(pairs)
        details[name + "_isotope_lines_only"] = mean_pct([(s[key].get("n_iso", 0), s["n_peaks"]) for s in stats])

    # Completeness: per spectrum, the mean over isotopes of found/expected (so an isotope
    # with hundreds of lines does not dominate), then the mean over spectra.
    per_spec = []
    for s in stats:
        fr = [c["found"] / c["expected"] for c in s["completeness"].values() if c["expected"] > 0]
        if fr:
            per_spec.append(100.0 * float(np.mean(fr)))
    comp_pairs = [
        (sum(c["found"] for c in s["completeness"].values()), sum(c["expected"] for c in s["completeness"].values()))
        for s in stats
    ]
    details["line_completeness_rate"] = float(np.mean(per_spec)) if per_spec else 0.0
    details["line_completeness_rate_pooled"] = pooled_pct(comp_pairs)
    details["spectra_with_testable_lines"] = len(per_spec)

    details["mean_peaks_per_spectrum"] = float(np.mean([s["n_peaks"] for s in stats])) if stats else 0.0
    details["mean_matched_isotopes"] = float(np.mean([len(s["all"]["isotopes"]) for s in stats])) if stats else 0.0
    details["mean_verified_isotopes"] = float(np.mean([len(s["verified"]["isotopes"]) for s in stats])) if stats else 0.0
    details["spectra_without_peaks"] = sum(1 for s in stats if s["n_peaks"] == 0)
    details["num_spectra"] = len(stats)
    details["per_spectrum"] = [
        {"n_peaks": s["n_peaks"], "matched": s["all"]["isotopes"], "verified": s["verified"]["isotopes"],
         "completeness": s["completeness"]}
        for s in stats
    ]

    if verbose:
        print(
            f"   [PeakID] peaks identified: {details['peak_identification_rate']:.1f}% (all matched isotopes) | "
            f"{details['verified_peak_identification_rate']:.1f}% (intensity-verified) | "
            f"line completeness: {details['line_completeness_rate']:.1f}% | "
            f"{details['mean_peaks_per_spectrum']:.1f} peaks, {details['mean_matched_isotopes']:.1f} matched / "
            f"{details['mean_verified_isotopes']:.1f} verified isotopes per spectrum"
        )
    return details


def calculate_peak_identification_rate(gen_data, gen_coeffs, return_details=False, **kwargs):
    """Two rates: (% peaks from ANY matched isotope, % peaks from intensity-VERIFIED isotopes).
    See ``calculate_identification_metrics`` for the arguments."""
    d = calculate_identification_metrics(gen_data, gen_coeffs, **kwargs)
    if return_details:
        return d
    return d["peak_identification_rate"], d["verified_peak_identification_rate"]


def calculate_line_completeness_rate(gen_data, gen_coeffs, return_details=False, **kwargs):
    """% of lines stronger than each isotope's weakest detected line that are present.
    See ``calculate_identification_metrics`` for the arguments."""
    d = calculate_identification_metrics(gen_data, gen_coeffs, **kwargs)
    return d if return_details else d["line_completeness_rate"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculate baseline metrics on a spectrum matrix."
    )
    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Path to spectrum_matrix.npy",
    )
    parser.add_argument("--peak_method", choices=["savgol", "smoothed"], default="savgol",
                        help="Peak extractor for the identification-rate baseline.")
    parser.add_argument("--peak_samples", type=int, default=200,
                        help="Number of real spectra used for the identification-rate baseline.")
    parser.add_argument("--skip_peak_id", action="store_true", help="Skip the identification-rate baseline.")
    args = parser.parse_args()

    data_path = args.data_path
    if data_path is None:
        if os.path.exists("data/Baq/spectrum_matrix.npy"):
            data_path = "data/Baq/spectrum_matrix.npy"
        elif os.path.exists("data/IAEA/spectrum_matrix.npy"):
            data_path = "data/IAEA/spectrum_matrix.npy"
        else:
            data_path = "data/Baq/spectrum_matrix.npy"

    print(f"Loading data from {data_path}...")
    try:
        data = np.load(data_path).astype(np.float32)
    except FileNotFoundError:
        print(f"Error: Could not find {data_path}. Please check the path.")
        exit(1)

    print("Applying log1p and global max normalization...")
    log_matrix = np.log1p(data)
    max_val = np.max(log_matrix)
    data = log_matrix / max_val

    print(f"Total data shape: {data.shape}")
    N = data.shape[0]

    if N < 4:
        print("Error: Not enough data points to split and calculate metrics.")
        exit(1)

    np.random.seed(0)
    indices = np.random.permutation(N)
    shuffled_data = data[indices]

    midpoint = N // 2
    half_a = shuffled_data[:midpoint]
    half_b = shuffled_data[midpoint:]

    print(
        f"Split data into Half A (shape: {half_a.shape}) and Half B (shape: {half_b.shape})"
    )

    target_components = 128
    safe_components = min(target_components, half_a.shape[0])

    if safe_components < target_components:
        print(
            f"Note: Reduced PCA components to {safe_components} due to small sample size."
        )

    print("\n--- Calculating Baselines (Real vs Real) ---")

    baseline_fd = calculate_fid(half_a, half_b, n_components=safe_components)
    print(f"Baseline Fréchet Distance (FD): {baseline_fd:.6f}")

    baseline_kid = calculate_kid(half_a, half_b)
    print(f"Baseline Polynomial MMD (KID):  {baseline_kid:.6f}")

    baseline_f_mem = calculate_f_mem(half_a, half_b)
    print(f"Baseline fractional memorization (f_mem):  {baseline_f_mem:.6f}")

    baseline_ndb_data = calculate_ndb(half_a, half_b, n_clusters=30)
    ndb_score = baseline_ndb_data["ndb_score"]
    max_bins = baseline_ndb_data["max_bins"]
    print(f"Baseline NDB Score:             {ndb_score} / {max_bins} bins")

    coeff_path = Path(data_path).parent / "coeff_matrix.npy"
    if args.skip_peak_id:
        pass
    elif coeff_path.exists():
        raw_counts = np.load(data_path).astype(np.float32)[indices]
        raw_coeffs = np.load(coeff_path).astype(np.float64)[indices]
        n_peak = min(args.peak_samples, len(raw_counts))
        print(f"\n--- Peak identification on {n_peak} real spectra (method: {args.peak_method}) ---")
        real_id = calculate_identification_metrics(
            raw_counts[:n_peak],
            raw_coeffs[:n_peak],
            max_val=None,      # raw counts
            bounds_path=None,  # raw keV coefficients
            method=args.peak_method,
        )
        print(f"Baseline Peak Identification Rate (all matched):  {real_id['peak_identification_rate']:.2f}%")
        print(f"Baseline Peak Identification Rate (verified):     {real_id['verified_peak_identification_rate']:.2f}%")
        print(f"Baseline Line Completeness Rate:                  {real_id['line_completeness_rate']:.2f}%")
    else:
        print(f"\nSkipping peak identification baseline: {coeff_path} not found.")
