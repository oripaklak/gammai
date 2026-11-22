"""Saving extracted peaks to a .txt report and reading them back.

Only a .txt file is written (no .csv). The report is human readable, and
``load_peaks`` parses it back (it also still accepts the old CSV files,
DataFrames and in-memory row lists).
"""

import csv
import io
import os
import re
from pathlib import Path

import numpy as np

from .peak_extraction import extract_gamma_peaks, extract_gamma_peaks_smoothed

DEFAULT_PEAKS_FILENAME = "extracted_peaks.txt"


def _per_sample_coeffs(calib_coeffs, i, num_samples):
    """calib_coeffs may be None, one shared 1D vector, or one vector per sample."""
    if calib_coeffs is None:
        return None
    arr = np.asarray(calib_coeffs, dtype=float)
    if arr.ndim > 1 and len(arr) == num_samples:
        return arr[i]
    return arr


def _write_report(save_dir, filename, header_lines, num_samples, rows_by_sample, fmt_row):
    os.makedirs(save_dir, exist_ok=True)
    txt_path = os.path.join(save_dir, filename)
    with open(txt_path, "w", encoding="utf-8") as f:
        for line in header_lines:
            f.write(line + "\n")
        f.write("\n")
        for i in range(num_samples):
            f.write(f"--- Sample {i + 1}/{num_samples} ---\n")
            rows = rows_by_sample.get(i + 1, [])
            if not rows:
                f.write("  No peaks detected.\n")
            for r in rows:
                f.write("  " + fmt_row(r) + "\n")
            f.write("\n")
    return txt_path


def save_extracted_peaks_to_files(
    generated_counts,
    save_dir,
    calib_coeffs=None,
    min_prominence=10.0,
    min_distance=50,
    window_len=21,
    bounds_path=None,
    filename=DEFAULT_PEAKS_FILENAME,
):
    """Runs ``extract_gamma_peaks`` (Savitzky-Golay version) on every spectrum
    and writes one .txt report. Returns the list of peak rows (dicts)."""
    num_samples = len(generated_counts)
    rows_by_sample, all_rows = {}, []

    for i in range(num_samples):
        peaks = extract_gamma_peaks(
            generated_counts[i],
            calib_coeffs=_per_sample_coeffs(calib_coeffs, i, num_samples),
            min_prominence=min_prominence,
            min_distance=min_distance,
            window_len=window_len,
            bounds_path=bounds_path,
        )
        rows = []
        for p_idx, (ch, E, cnt, prom) in enumerate(
            zip(peaks["indices"], peaks["energies"], peaks["counts"], peaks["prominences"]),
            start=1,
        ):
            rows.append({
                "Sample_ID": i + 1,
                "Peak_Num": p_idx,
                "Channel": int(ch),
                "Energy_keV": round(float(E), 2),
                "Counts": int(round(cnt)),
                "Prominence": round(float(prom), 2),
            })
        rows_by_sample[i + 1] = rows
        all_rows.extend(rows)

    header = [
        f"=== Extracted Gamma Photopeaks Report (method: savgol | Prominence >= {min_prominence}, "
        f"{num_samples} Samples) ===",
        f"Parameters: min_prominence={min_prominence}, min_distance={min_distance}, "
        f"window_len={window_len}",
    ]

    def fmt(r):
        return (
            f"Peak {r['Peak_Num']:02d}: Channel = {r['Channel']:4d} | Energy = {r['Energy_keV']:7.2f} keV | "
            f"Counts = {r['Counts']:6d} | Prominence = {r['Prominence']:6.2f}"
        )

    txt_path = _write_report(save_dir, filename, header, num_samples, rows_by_sample, fmt)
    print(f"Saved {len(all_rows)} extracted peaks to: {txt_path}")
    return all_rows


def save_extracted_peaks_to_files_smoothed(
    generated_counts,
    save_dir,
    calib_coeffs=None,
    confidence_factor=3.5,
    fwhm=10.0,
    bounds_path=None,
    min_energy=0.0,
    min_distance=20,
    smoothing_iterations=5,
    filename=DEFAULT_PEAKS_FILENAME,
    **kwargs,
):
    """Runs ``extract_gamma_peaks_smoothed`` (Mariscotti + Gaussian fit) on every
    spectrum and writes one .txt report. Returns the list of peak rows (dicts).

    Extra ``**kwargs`` are accepted and ignored for backward compatibility.
    """
    num_samples = len(generated_counts)
    rows_by_sample, all_rows = {}, []

    for i in range(num_samples):
        peaks = extract_gamma_peaks_smoothed(
            generated_counts[i],
            calib_coeffs=_per_sample_coeffs(calib_coeffs, i, num_samples),
            fwhm=fwhm,
            confidence_factor=confidence_factor,
            smoothing_iterations=smoothing_iterations,
            min_distance=min_distance,
            min_energy=min_energy,
            bounds_path=bounds_path,
        )
        rows = []
        for p_idx, (ch, E, cnt, area, r2, w) in enumerate(
            zip(
                peaks["indices"], peaks["energies"], peaks["counts"],
                peaks["net_areas"], peaks["r2_adjusted"], peaks["fwhm"],
            ),
            start=1,
        ):
            rows.append({
                "Sample_ID": i + 1,
                "Peak_Num": p_idx,
                "Channel": int(ch),
                "Energy_keV": round(float(E), 2),
                "Counts": int(round(cnt)),
                "Net_Area": round(float(area), 1),
                "R2_Adjusted": round(float(r2), 4),
                "FWHM_Channels": round(float(w), 2),
            })
        rows_by_sample[i + 1] = rows
        all_rows.extend(rows)

    header = [
        "=== Extracted Gamma Photopeaks Report (method: smoothed / Mariscotti) ===",
        f"Parameters: confidence_factor={confidence_factor}, fwhm={fwhm} ch, "
        f"smoothing_iterations={smoothing_iterations}, min_distance={min_distance}, "
        f"min_energy={min_energy}",
    ]

    def fmt(r):
        return (
            f"Peak {r['Peak_Num']:02d}: Channel = {r['Channel']:4d} | Energy = {r['Energy_keV']:7.2f} keV | "
            f"Counts = {r['Counts']:6d} | Net Area = {r['Net_Area']:9.1f} | "
            f"Adj R^2 = {r['R2_Adjusted']:6.4f} | FWHM = {r['FWHM_Channels']:5.2f} ch"
        )

    txt_path = _write_report(save_dir, filename, header, num_samples, rows_by_sample, fmt)
    print(f"Saved {len(all_rows)} extracted peaks to: {txt_path}")
    return all_rows


# ---------------------------------------------------------------------------
# Reading peaks back
# ---------------------------------------------------------------------------
_KEY_MAP = {
    "channel": "channel",
    "energy": "energy",
    "energy_kev": "energy",
    "counts": "counts",
    "prominence": "prominence",
    "net_area": "net_area",
    "netarea": "net_area",
    "adj_r^2": "r2_adjusted",
    "r2_adjusted": "r2_adjusted",
    "fwhm": "fwhm",
    "fwhm_channels": "fwhm",
    "peak_num": "peak_num",
    "sample_id": "sample_id",
}
_NUM_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_SAMPLE_RE = re.compile(r"^-+\s*Sample\s+(\d+)")
_PEAK_RE = re.compile(r"^\s*Peak\s+(\d+)\s*:(.*)$")


def _normalise_row(raw: dict, default_sample=1) -> dict | None:
    rec = {}
    for key, val in raw.items():
        if key is None or val is None or val == "":
            continue
        norm = _KEY_MAP.get(str(key).strip().lower().replace(" ", "_"))
        if norm is None:
            continue
        m = _NUM_RE.search(str(val))
        if m:
            rec[norm] = float(m.group())
    if "energy" not in rec:
        return None
    rec["sample_id"] = int(rec.get("sample_id", default_sample))
    if "channel" in rec:
        rec["channel"] = int(round(rec["channel"]))
    return rec


def _parse_txt(text: str) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    sample = 1
    for line in text.splitlines():
        m = _SAMPLE_RE.match(line.strip())
        if m:
            sample = int(m.group(1))
            continue
        m = _PEAK_RE.match(line)
        if not m:
            continue
        raw = {"peak_num": m.group(1)}
        for part in m.group(2).split("|"):
            if "=" in part:
                k, v = part.split("=", 1)
                raw[k.strip()] = v.strip()
        rec = _normalise_row(raw, default_sample=sample)
        if rec:
            grouped.setdefault(sample, []).append(rec)
    return grouped


def _parse_csv(text: str) -> dict[int, list[dict]]:
    grouped: dict[int, list[dict]] = {}
    for raw in csv.DictReader(io.StringIO(text.strip())):
        rec = _normalise_row(raw)
        if rec:
            grouped.setdefault(rec["sample_id"], []).append(rec)
    return grouped


def load_peaks(peak_list) -> dict[int, list[dict]]:
    """Loads peaks grouped by sample id.

    ``peak_list`` may be: a path to the .txt report (or a legacy .csv), the raw
    text of either, a pandas DataFrame, a list of row dicts (as returned by the
    save functions), or a single ``extract_gamma_peaks*`` result dict.

    Each peak is a dict with at least ``energy`` and, when available,
    ``channel``, ``counts``, ``prominence``, ``net_area``, ``r2_adjusted``, ``fwhm``.
    """
    if isinstance(peak_list, dict) and "energies" in peak_list:
        recs = []
        n = len(peak_list["energies"])
        for j in range(n):
            rec = {"sample_id": 1, "energy": float(peak_list["energies"][j])}
            if "indices" in peak_list:
                rec["channel"] = int(peak_list["indices"][j])
            for src, dst in [("counts", "counts"), ("net_areas", "net_area"),
                             ("fwhm", "fwhm"), ("prominences", "prominence")]:
                if src in peak_list and len(peak_list[src]) == n:
                    rec[dst] = float(peak_list[src][j])
            recs.append(rec)
        return {1: recs}

    if hasattr(peak_list, "iterrows"):  # pandas DataFrame
        grouped: dict[int, list[dict]] = {}
        for _, row in peak_list.iterrows():
            rec = _normalise_row(row.to_dict())
            if rec:
                grouped.setdefault(rec["sample_id"], []).append(rec)
        return grouped

    if isinstance(peak_list, (list, tuple)):
        grouped = {}
        for row in peak_list:
            rec = _normalise_row(dict(row))
            if rec:
                grouped.setdefault(rec["sample_id"], []).append(rec)
        return grouped

    if isinstance(peak_list, Path) or (isinstance(peak_list, str) and "\n" not in peak_list.strip()):
        path = Path(peak_list)
        if not path.exists():
            raise FileNotFoundError(f"Peak file not found: {path}")
        text = path.read_text(encoding="utf-8")
    else:
        text = str(peak_list)

    is_txt_report = bool(re.search(r"(?m)^\s*Peak\s+\d+\s*:", text)) or bool(
        re.search(r"(?m)^\s*-+\s*Sample\s+\d+", text)
    )
    if is_txt_report:
        return _parse_txt(text)  # may legitimately be empty ("No peaks detected")
    first_line = text.strip().splitlines()[0] if text.strip() else ""
    if "Energy" not in first_line:
        raise ValueError(
            "Could not find any peaks (no 'Peak NN:' lines and no 'Energy_keV' CSV column)."
        )
    return _parse_csv(text)
