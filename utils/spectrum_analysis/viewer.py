"""Interactive, zoomable spectrum viewer (self-contained HTML, opens in any browser).

Shows the spectrum with
  * located peaks, coloured by status (isotope line / secondary peak / unexplained),
    with full details on hover (assignment reasoning, secondary notes, significance);
  * possible MISSED peaks: candidates found by re-running the extractor with relaxed
    thresholds that are >= ``min_candidate_sigma`` above background in the raw data;
  * EXPECTED lines of identified isotopes that were not located although their predicted
    area (isotope scale from the intensity check x I x efficiency) is above the Currie
    detection limit - i.e. lines you should be able to see.

Zoom: drag a box or scroll; double-click resets. Pan with the hand tool (top right).
Click legend entries to hide / show layers. Log / linear buttons top-left.
"""

import html
import webbrowser
from pathlib import Path

import numpy as np

from .calibration import compute_energies, energy_to_channel
from .assignment import pretty_isotope_name
from .isotope_identification import ASSIGNMENT_KEY, INTENSITY_KEY, SECONDARY_KEY, UNASSIGNED_KEY
from .peak_extraction import get_peak_extractor
from .peak_metrics import currie_detection_limit, expected_fwhm_channels, make_efficiency, measure_peak

SPECIAL_KEYS = {ASSIGNMENT_KEY, INTENSITY_KEY, SECONDARY_KEY, UNASSIGNED_KEY}
COLORS = {"isotope": "#1a9850", "unverified": "#91cf60", "secondary": "#f28e2b", "unexplained": "#d62728",
          "candidate": "#7f7f7f", "expected": "#7b3294", "spectrum": "#1f4e9c"}


def _relaxed_kwargs(method, peak_kwargs):
    kw = dict(peak_kwargs or {})
    if method == "savgol":
        kw["min_prominence"] = 0.5 * kw.get("min_prominence", 10.0)
    else:
        kw["confidence_factor"] = 0.6 * kw.get("confidence_factor", 3.5)
    kw["min_distance"] = max(3, int(kw.get("min_distance", 20)) // 2)
    return kw


def find_missed_peak_candidates(spectrum, coeffs, located_energies, method="savgol", peak_kwargs=None,
                                min_sigma=2.0):
    """Peaks the relaxed extractor finds that are not in the located list."""
    extractor = get_peak_extractor(method)
    relaxed = extractor(spectrum, calib_coeffs=coeffs, **_relaxed_kwargs(method, peak_kwargs))
    L = len(spectrum)
    located_ch = [energy_to_channel(e, coeffs, L) if coeffs is not None else e for e in located_energies]
    out = []
    for ch, e in zip(relaxed["indices"], relaxed["energies"]):
        fw = expected_fwhm_channels(e, coeffs, L)
        if any(abs(ch - c) <= max(2.0, fw) for c in located_ch):
            continue
        m = measure_peak(spectrum, float(e), coeffs, channel=int(ch), avoid_channels=located_ch)
        if m["significance"] >= min_sigma:
            out.append({"energy": float(e), "channel": int(ch), "counts": float(spectrum[int(ch)]),
                        "significance": m["significance"], "net_area": m["net_area"]})
    return out


def _calib_offset(result, nudat_db):
    diffs = []
    for iso, energies in result.items():
        if iso in SPECIAL_KEYS or iso not in nudat_db:
            continue
        refs = [float(l["energy"]) for l in nudat_db[iso] if l.get("energy") is not None]
        for e in energies:
            if refs:
                r = min(refs, key=lambda x: abs(x - e))
                diffs.append(e - r)
    return float(np.median(diffs)) if diffs else 0.0


def _wrap(text, width=90):
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    lines.append(cur)
    return "<br>".join(html.escape(l) for l in lines)


def make_spectrum_viewer(
    spectrum,
    coeffs,
    peaks,
    result=None,
    nudat_db=None,
    save_path="spectrum_viewer.html",
    title="Spectrum",
    method="savgol",
    peak_kwargs=None,
    show_missed=True,
    min_candidate_sigma=3.0,
    expected_min_intensity=0.5,
    efficiency=None,
    energy_tol=1.5,
    min_energy=40.0,
    offline=True,
    open_browser=False,
):
    """Writes an interactive HTML viewer and returns its path.

    Args:
        spectrum: raw counts (1D). coeffs: raw keV calibration (None -> channel axis).
        peaks: located peaks - list of dicts with ``energy`` (+ channel, counts), e.g.
               ``load_peaks(txt_path)[1]``.
        result: the ``extract_isotopes`` dict for this spectrum (assignments, notes).
        nudat_db: NuDat dict (needed for the expected-line layer).
        method / peak_kwargs: the extractor that located the peaks (relaxed for candidates).
        offline: embed plotly.js (~4 MB, works without internet) or load it from a CDN.
        open_browser: open the file in the default browser when done.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover
        raise ImportError("The spectrum viewer needs plotly:  pip install plotly") from exc

    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    x = compute_energies(coeffs, L) if coeffs is not None else np.arange(L, dtype=float)
    x_label = "Energy (keV)" if coeffs is not None else "Channel"
    result = result or {}
    nudat_db = nudat_db or {}

    iso_by_energy = {}
    for iso, energies in result.items():
        if iso in SPECIAL_KEYS:
            continue
        for e in energies:
            iso_by_energy.setdefault(round(float(e), 2), []).append(iso)
    secondary = {round(float(k), 2): v for k, v in result.get(SECONDARY_KEY, {}).items()}
    assignment = {round(float(k), 2): v for k, v in result.get(ASSIGNMENT_KEY, {}).items()}

    fig = go.Figure()
    fig.add_trace(go.Scattergl(
        x=x, y=np.maximum(spectrum, 0.5), mode="lines", name="Spectrum",
        line=dict(color=COLORS["spectrum"], width=1),
        hovertemplate=f"{x_label.split()[0]} %{{x:.2f}}<br>Counts %{{y:.0f}}<extra></extra>",
    ))

    # ---- located peaks
    groups = {"isotope": [], "unverified": [], "secondary": [], "unexplained": []}
    report = result.get(INTENSITY_KEY, {})
    for p in peaks:
        e = round(float(p["energy"]), 2)
        ch = p.get("channel")
        if ch is None:
            ch = int(round(energy_to_channel(e, coeffs, L))) if coeffs is not None else int(e)
        y = max(float(spectrum[int(ch)]), 0.5)
        lines = [f"<b>{e:.2f} keV</b> (channel {int(ch)}, {y:.0f} counts)"]
        if coeffs is not None:
            m = measure_peak(spectrum, e, coeffs, channel=int(ch))
            lines.append(f"Net area {m['net_area']:.0f} ± {m['net_area_unc']:.0f} ({m['significance']:.1f}σ), "
                         f"FWHM {m['fwhm_keV']:.2f} keV")
        if e in iso_by_energy:
            isos = iso_by_energy[e]
            label = " / ".join(pretty_isotope_name(i) for i in isos)
            verified = any(report.get(i, {}).get("verdict", "").startswith("consistent") for i in isos)
            status = "isotope" if verified or not report else "unverified"
            lines.append(f"<b>Isotope: {html.escape(label)}</b>")
            for i in isos:
                if i in report:
                    lines.append(_wrap(f"Intensity check {pretty_isotope_name(i)}: {report[i]['verdict']}"))
        elif e in secondary:
            status, label = "secondary", secondary[e][0].split(":")[0].split("] ")[-1]
        elif e >= min_energy or not secondary:
            status, label = "unexplained", "?"
            lines.append("<b>Unexplained</b>")
        else:
            status, label = "unexplained", "?"
        if e in assignment:
            lines.append(_wrap(assignment[e]))
        for note in secondary.get(e, [])[:4]:
            lines.append(_wrap(note))
        groups[status].append((float(p["energy"]), y, label, "<br>".join(lines)))

    names = {"isotope": "Located: isotope line (intensity-verified)",
             "unverified": "Located: isotope line (not verified)", "secondary": "Located: secondary peak",
             "unexplained": "Located: unexplained"}
    for status, items in groups.items():
        if not items:
            continue
        fig.add_trace(go.Scatter(
            x=[i[0] for i in items], y=[i[1] * 1.15 for i in items], mode="markers+text",
            name=names[status], text=[i[2] if status != "unexplained" else "" for i in items],
            textposition="top center", textfont=dict(size=10, color=COLORS[status] if status != "unverified"
                                                     else "#5a9e2f"),
            marker=dict(symbol="triangle-down", size=11, color=COLORS[status], line=dict(width=1, color="white")),
            hovertext=[i[3] for i in items], hoverinfo="text",
        ))

    # ---- possible missed peaks
    n_missed = 0
    if show_missed:
        cands = find_missed_peak_candidates(spectrum, coeffs, [p["energy"] for p in peaks], method,
                                            peak_kwargs, min_sigma=min_candidate_sigma)
        n_missed = len(cands)
        if cands:
            fig.add_trace(go.Scatter(
                x=[c["energy"] for c in cands], y=[max(c["counts"], 0.5) * 1.15 for c in cands], mode="markers",
                name=f"Possible missed peak (relaxed search, ≥{min_candidate_sigma:g}σ)",
                marker=dict(symbol="triangle-down-open", size=11, color=COLORS["candidate"], line=dict(width=2)),
                hovertext=[f"<b>Possible missed peak</b><br>{c['energy']:.2f} keV (channel {c['channel']})<br>"
                           f"{c['significance']:.1f}σ in raw counts, net area {c['net_area']:.0f}" for c in cands],
                hoverinfo="text",
            ))

    # ---- expected-visible but not located lines of identified isotopes
    n_expected = 0
    report = result.get(INTENSITY_KEY, {})
    if nudat_db and coeffs is not None and report:
        eps = make_efficiency(efficiency)
        offset = _calib_offset(result, nudat_db)
        located = [float(p["energy"]) for p in peaks]
        located_ch = [energy_to_channel(e, coeffs, L) for e in located]
        ex_x, ex_y, ex_t = [], [], []
        for iso in result:
            k = report.get(iso, {}).get("scale_k")
            if iso in SPECIAL_KEYS or not k or report[iso].get("verdict", "").startswith("inconsistent"):
                continue
            for ln in nudat_db.get(iso, []):
                e, i = ln.get("energy"), ln.get("intensity")
                if e is None or i is None or i < expected_min_intensity:
                    continue
                e_obs = float(e) + offset
                if not (min_energy <= e_obs <= x[-1]):
                    continue
                ch = int(round(energy_to_channel(e_obs, coeffs, L)))
                # located, or too close to a located peak to be resolved -> not a miss
                resolve = max(energy_tol, 2.5 * expected_fwhm_channels(e_obs, coeffs, L) * float(np.gradient(x)[ch]),
                              (peak_kwargs or {}).get("min_distance", 0) * float(np.gradient(x)[ch]))
                if any(abs(o - e_obs) <= resolve for o in located):
                    continue
                m = measure_peak(spectrum, float(e), coeffs, channel=ch, avoid_channels=located_ch)
                expected = k * float(i) * float(eps(float(e)))
                limit = currie_detection_limit(m["background"])
                if expected < limit:
                    continue  # too weak to be seen: not a miss
                ex_x.append(e_obs)
                ex_y.append(max(float(spectrum[ch]), 0.5))
                ex_t.append(f"<b>Expected {html.escape(pretty_isotope_name(iso))} line, not located</b><br>"
                            f"{float(e):.2f} keV ({i:.3g}%) at {e_obs:.2f} keV (offset {offset:+.2f})<br>"
                            f"predicted area {expected:.0f} vs detection limit {limit:.0f}; "
                            f"measured {m['net_area']:.0f} ± {m['net_area_unc']:.0f}")
        n_expected = len(ex_x)
        if ex_x:
            fig.add_trace(go.Scatter(
                x=ex_x, y=ex_y, mode="markers", name="Expected visible line, not located",
                marker=dict(symbol="x-thin-open", size=11, color=COLORS["expected"], line=dict(width=2)),
                hovertext=ex_t, hoverinfo="text",
            ))

    fig.update_layout(
        title=dict(text=f"{html.escape(title)} — {len(peaks)} located peaks, {n_missed} possible missed, "
                        f"{n_expected} expected lines not located"
                        "<br><sup>Drag or scroll to zoom, double-click to reset, click legend items to hide "
                        "layers, hover a marker for details</sup>", x=0.01),
        template="plotly_white", hovermode="closest", dragmode="zoom", height=720,
        legend=dict(orientation="h", y=-0.14, x=0),
        margin=dict(l=60, r=20, t=90, b=40),
        xaxis=dict(title=x_label, showspikes=True, spikemode="across", spikethickness=1),
        yaxis=dict(title="Counts", type="log", fixedrange=False),
        updatemenus=[dict(type="buttons", direction="left", x=1.0, xanchor="right", y=1.12, showactive=True, buttons=[
            dict(label="Log", method="relayout", args=[{"yaxis.type": "log", "yaxis.autorange": True}]),
            dict(label="Linear", method="relayout", args=[{"yaxis.type": "linear", "yaxis.autorange": True}]),
        ])],
    )
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(save_path, include_plotlyjs=True if offline else "cdn",
                   config={"scrollZoom": True, "displaylogo": False,
                           "toImageButtonOptions": {"format": "png", "scale": 2}})
    if open_browser:
        webbrowser.open(save_path.resolve().as_uri())
    return save_path
