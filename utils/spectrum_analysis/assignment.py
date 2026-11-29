"""One peak -> one isotope.

The plain library match lets every isotope with a line near a peak claim it, so
e.g. a 160 keV peak ends up under 47Sc, 123I, 236Np and 123mTe at once. In a
real spectrum a peak almost always has a single source, so contested peaks are
resolved here.

Each isotope gets a prior score
    P(iso) = support x time_factor x verdict_factor
  support        number of distinct peaks it explains with lines >= T
                 (+0.25 per weak line it explains)
  time_factor    decay factor f = 2^(-t/T1/2) when the sample age t is known
                 (the factor RadPro's decay calculator returns), otherwise a soft
                 prior T/(T + typical_delay); T is the *supported* half-life
                 (longest-lived ancestor), so 214Bi / 208Tl in equilibrium survive
  verdict_factor from the intensity check, when available

Each (peak, isotope, line) candidate is scored
    s = P(iso) x exp(-0.5 * (delta / sigma)^2) x line_factor
with delta measured AFTER the calibration-offset correction.

Weak lines (below the matching threshold T) of an isotope that is already
established (>= ``min_lines_for_weak`` strong lines) may claim a peak - e.g. the
133Ba 160.61 keV line (0.64 %). If the spectrum is available, a weak-line claim
is refused when the peak is far too large for such a weak line.

Peaks are assigned to the best candidate; isotopes that lose a required line
(require_all) or all their lines are removed and the assignment is repeated
until stable. Two isotopes may share a peak only when they emit the same line
AND one is a decay-chain ancestor of the other (113Sn -> 113mIn, 391.7 keV).
"""

import json
import math
import re
from pathlib import Path


import numpy as np

from .calibration import energy_to_channel
from .peak_metrics import expected_fwhm_channels, make_efficiency, net_peak_area

HALF_LIFE_PATH = Path(__file__).with_name("half_lives.json")
YEAR_S = 365.2422 * 86400.0
_HL_CACHE = {}


def load_half_lives(path=HALF_LIFE_PATH):
    """{isotope key: {half_life_s, supported_half_life_s?, supported_by?, ancestors?, source}}."""
    key = str(path)
    if key not in _HL_CACHE:
        with open(path, "r", encoding="utf-8") as f:
            _HL_CACHE[key] = json.load(f)
    return _HL_CACHE[key]


def decay_factor(half_life_s, elapsed_s):
    """Fraction of the activity left after ``elapsed_s``: f = 2^(-t / T1/2)
    (identical to the decay calculator at radprocalculator.com/Decay.aspx)."""
    if half_life_s is None or not math.isfinite(half_life_s):
        return 1.0
    if half_life_s <= 0:
        return 0.0
    return float(2.0 ** (-elapsed_s / half_life_s))


def time_factor(iso, half_lives, decay_time_s=None, typical_delay_s=86400.0, floor=1e-3):
    """Plausibility of finding ``iso`` in the measurement given its half-life."""
    info = half_lives.get(iso)
    if not info:
        return 0.5, None  # unknown: neutral-ish
    t_half = info.get("supported_half_life_s", info.get("half_life_s"))
    if t_half is None:
        return 0.5, None
    if not math.isfinite(t_half):
        return 1.0, t_half
    if decay_time_s is not None:
        return max(decay_factor(t_half, decay_time_s), floor), t_half
    return max(t_half / (t_half + typical_delay_s), floor), t_half


def pretty_isotope_name(key):
    """'144Tb[E=396.9keV;T1/2=4.25s;Jpi=(6-)]' -> '144mTb[396.9 keV]'; plain keys unchanged."""
    m = re.match(r"^(\d+)([A-Z][a-z]?)\[E=([0-9.]+)\s*keV", key)
    return f"{m.group(1)}m{m.group(2)}[{float(m.group(3)):g} keV]" if m else key


def format_half_life(t):
    if t is None:
        return "unknown"
    if not math.isfinite(t):
        return "stable"
    for unit, size in (("y", YEAR_S), ("d", 86400.0), ("h", 3600.0), ("min", 60.0), ("s", 1.0)):
        if t >= size:
            return f"{t / size:.3g} {unit}"
    return f"{t:.3g} s"


VERDICT_FACTORS = (
    ("consistent", 1.0),
    ("single line", 0.7),
    ("tension", 0.5),
    ("inconsistent", 0.15),
)


def _verdict_factor(report, iso):
    if not report or iso not in report:
        return 1.0
    verdict = report[iso].get("verdict", "")
    for prefix, factor in VERDICT_FACTORS:
        if verdict.startswith(prefix):
            return factor * (0.5 if "missing" in verdict and prefix != "inconsistent" else 1.0)
    return 1.0


def _chain_related(a, b, half_lives):
    return a in (half_lives.get(b, {}).get("ancestors") or []) or b in (half_lives.get(a, {}).get("ancestors") or [])


def robust_calibration_offset(isotope_lines):
    """delta = median(E_obs - E_ref), preferring isotopes with >= 2 matched peaks
    (single-line coincidences are the least reliable)."""
    multi = {iso: ls for iso, ls in isotope_lines.items() if len({m["obs_energy"] for m in ls}) >= 2}
    use = multi or isotope_lines
    diffs = [m["obs_energy"] - m["ref_energy"] for ls in use.values() for m in ls]
    return float(np.median(diffs)) if diffs else 0.0


def resolve_peak_assignments(
    energies,
    nudat_db,
    isotope_lines,
    intensity_threshold=10.0,
    energy_tol=1.5,
    min_energy=40.0,
    require_all=True,
    calib_offset=0.0,
    intensity_report=None,
    half_lives=None,
    decay_time_s=None,
    typical_delay_s=86400.0,
    weak_line_floor=0.1,
    min_lines_for_weak=1,
    min_time_factor=0.005,
    spectrum=None,
    coeffs=None,
    efficiency=None,
    max_iter=20,
):
    """Makes the peak -> isotope assignment exclusive.

    Args:
        energies: all peak energies of ONE spectrum (keV).
        isotope_lines: initial matches {iso: [{ref_energy, intensity, obs_energy}]}
            from ``match_isotope_lines``.
        calib_offset: delta in E_obs = E_true + delta (keV).
        intensity_report: optional output of ``check_intensity_consistency``.
        decay_time_s: time between production / reference date and measurement,
            if known -> time factor = 2^(-t/T1/2).
        typical_delay_s: used instead when the sample age is unknown (default 1 day).
        weak_line_floor: weakest NuDat line (%) that may claim a peak.
        min_lines_for_weak: strong lines an isotope needs before its weak lines may claim peaks.
        min_time_factor: isotopes whose time factor is below this are excluded outright
            (default: < 0.5 % left after the typical delay, i.e. T1/2 below ~7 min for 1 day).
            Short-lived chain members in equilibrium are protected by their supported half-life.
        spectrum / coeffs: raw counts + raw coefficients, enable the weak-line size check.

    Returns:
        resolved: {iso: [{ref_energy, intensity, obs_energy, weak}]} (exclusive, except
                  decay-chain partners emitting the same line)
        notes:    {obs_energy: "explanation of the choice"} for contested peaks
        priors:   {iso: {score, support, half_life, time_factor, verdict_factor}}
    """
    half_lives = load_half_lives() if half_lives is None else half_lives
    eps = make_efficiency(efficiency)
    scale_k = {iso: r.get("scale_k") for iso, r in (intensity_report or {}).items()}
    sigma_e = energy_tol / 2.0
    peaks = [e for e in energies if e >= min_energy]
    alive = set(isotope_lines)
    too_short = {}
    for iso in list(alive):
        tf, t_half = time_factor(iso, half_lives, decay_time_s, typical_delay_s, floor=0.0)
        if tf < min_time_factor:
            too_short[iso] = t_half
            alive.discard(iso)
    initially_matched = {e: sorted({iso for iso, ls in isotope_lines.items() for m in ls if m["obs_energy"] == e})
                         for e in peaks}

    def lines_of(iso):
        out = []
        for ln in nudat_db.get(iso, []):
            e, i = ln.get("energy"), ln.get("intensity")
            if e is None or i is None:
                continue
            e, i = float(e), float(i)
            if i >= weak_line_floor and e >= min_energy:
                out.append((e, i))
        return out

    all_lines = {iso: lines_of(iso) for iso in isotope_lines}

    def weak_claim_ok(iso, peak_e, ref_e, intensity):
        """Refuse a weak line that cannot account for a large peak."""
        k = scale_k.get(iso)
        if spectrum is None or coeffs is None or not k:
            return True
        L = len(spectrum)
        ch = int(round(energy_to_channel(peak_e, coeffs, L)))
        n, sig, _, _ = net_peak_area(spectrum, ch, expected_fwhm_channels(peak_e, coeffs, L),
                                     avoid_channels=[energy_to_channel(e, coeffs, L) for e in peaks])
        expected = k * intensity * float(eps(ref_e))
        return n <= 5.0 * expected + 3.0 * sig

    owner, new_owner, priors = {}, {}, {}
    for _ in range(max_iter):
        # --- isotope priors from current support
        support = {iso: 0.0 for iso in alive}
        if owner:
            for e, owners in owner.items():
                for iso, ref_e, i, weak in owners:
                    if iso in support:
                        support[iso] += 0.25 if weak else 1.0
        else:
            for iso in alive:
                support[iso] = float(len({m["obs_energy"] for m in isotope_lines[iso]}))
        priors = {}
        for iso in alive:
            tf, t_half = time_factor(iso, half_lives, decay_time_s, typical_delay_s)
            vf = _verdict_factor(intensity_report, iso)
            priors[iso] = {"score": support[iso] * tf * vf, "support": support[iso],
                           "half_life": format_half_life(t_half), "time_factor": round(tf, 4),
                           "verdict_factor": vf}
        strong_count = {iso: sum(1 for m in isotope_lines[iso]) for iso in alive}

        # --- candidates per peak
        new_owner = {}
        for e in peaks:
            cands = []
            for iso in alive:
                for ref_e, i in all_lines[iso]:
                    d = e - (ref_e + calib_offset)
                    if abs(d) > energy_tol:
                        continue
                    weak = i < intensity_threshold
                    if weak and (strong_count[iso] < min_lines_for_weak or not weak_claim_ok(iso, e, ref_e, i)):
                        continue
                    s = priors[iso]["score"] * math.exp(-0.5 * (d / sigma_e) ** 2) * (0.5 if weak else 1.0)
                    cands.append((s, iso, ref_e, i, weak, d))
            if not cands:
                continue
            cands.sort(key=lambda c: -c[0])
            best = cands[0]
            winners = [best]
            for c in cands[1:]:  # decay-chain partners emitting the same line share the peak
                if c[1] != best[1] and abs(c[2] - best[2]) < 0.05 and _chain_related(c[1], best[1], half_lives):
                    winners.append(c)
            best_per_iso = {}
            for c in winners:
                best_per_iso.setdefault(c[1], c)
            new_owner[e] = [(c[1], c[2], c[3], c[4]) for c in best_per_iso.values()]

        # --- drop isotopes that lost required lines
        owned = {iso: {ref for owners in new_owner.values() for (o, ref, _, _) in owners if o == iso} for iso in alive}
        dead = set()
        for iso in alive:
            required = [m["ref_energy"] for m in isotope_lines[iso]]
            got = owned[iso]
            if not got or (require_all and any(all(abs(r - g) > 1e-6 for g in got) for r in required)):
                dead.add(iso)
        if not dead and new_owner == owner:
            break
        owner = new_owner
        if dead:
            alive -= dead
            owner = {}  # recompute support from scratch for the survivors
    else:
        owner = new_owner

    # --- outputs
    resolved = {}
    for e, owners in owner.items():
        for iso, ref_e, i, weak in owners:
            if iso in alive:
                resolved.setdefault(iso, []).append(
                    {"ref_energy": ref_e, "intensity": i, "obs_energy": e, "weak": bool(weak)}
                )
    for iso in resolved:
        resolved[iso].sort(key=lambda m: m["obs_energy"])

    notes = {}
    for e in peaks:
        winners = [iso for iso, ls in resolved.items() if any(m["obs_energy"] == e for m in ls)]
        losers = [iso for iso in initially_matched.get(e, []) if iso not in winners]

        def loser_text(iso):
            t = too_short.get(iso) if iso in too_short else time_factor(iso, half_lives, decay_time_s,
                                                                        typical_delay_s)[1]
            why = " - half-life too short" if iso in too_short else ""
            return f"{pretty_isotope_name(iso)} (T1/2 {format_half_life(t)}{why})"

        weak_win = [m for iso in winners for m in resolved[iso] if m["obs_energy"] == e and m["weak"]]
        if not losers and not weak_win:
            continue
        if winners:
            parts = []
            for iso in winners:
                m = next(m for m in resolved[iso] if m["obs_energy"] == e)
                tag = f"weak line {m['ref_energy']:.2f} keV ({m['intensity']:.3g}%)" if m["weak"] else \
                      f"line {m['ref_energy']:.2f} keV ({m['intensity']:.3g}%)"
                p = priors.get(iso, {})
                parts.append(f"{pretty_isotope_name(iso)} [{tag}, {len(resolved[iso])} peaks explained, T1/2 {p.get('half_life', '?')}, "
                             f"delta = {e - (m['ref_energy'] + calib_offset):+.2f} keV]")
            text = "Assigned to " + " + ".join(parts)
            if len(winners) > 1:
                text += " (decay-chain partners emitting the same line)"
            if losers:
                text += "; rejected: " + ", ".join(loser_text(i) for i in losers)
        else:
            gone = [loser_text(i) for i in losers]
            text = "Unassigned - candidates rejected: " + ", ".join(gone) + \
                   " (half-life too short, or their other required lines went to better candidates)"
        notes[e] = text

    final_priors = {iso: priors[iso] for iso in alive if iso in priors}
    return resolved, notes, final_priors
