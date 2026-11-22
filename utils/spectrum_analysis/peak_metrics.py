"""Peak measurements taken directly from the raw channel counts.

These are independent of which extractor found the peak, so the secondary-peak
checks and the intensity-consistency metric behave the same for both versions.
"""

import numpy as np

from .calibration import energy_to_channel, kev_per_channel


def expected_fwhm_kev(energy_kev, a=1.0, b=0.0022):
    """Typical coaxial HPGe resolution, FWHM(E) = sqrt(a + b*E) keV
    (~1.1 keV at 122 keV, ~2.0 keV at 1332 keV). Used only as a fallback /
    sanity range when the width cannot be measured from the data."""
    return float(np.sqrt(a + b * max(float(energy_kev), 0.0)))


def expected_fwhm_channels(energy_kev, coeffs, num_channels):
    if coeffs is None:
        return 8.0
    return expected_fwhm_kev(energy_kev) / kev_per_channel(energy_kev, coeffs, num_channels)


def measure_fwhm_channels(spectrum, channel, guess):
    """Measures FWHM (channels) from half-maximum crossings of the
    background-subtracted peak. Falls back to ``guess`` for weak/odd shapes."""
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    half_win = int(max(4, round(2.5 * guess)))
    lo, hi = max(0, channel - half_win), min(L, channel + half_win + 1)
    seg = spectrum[lo:hi]
    if len(seg) < 5:
        return float(guess)
    edge = max(2, len(seg) // 8)
    base = np.linspace(np.mean(seg[:edge]), np.mean(seg[-edge:]), len(seg))
    net = seg - base
    c = int(np.clip(channel - lo, 0, len(seg) - 1))
    peak = net[c]
    if peak <= 0 or peak < 3 * np.sqrt(max(np.mean(base), 1.0)):
        return float(guess)
    half = peak / 2.0
    left = c
    while left > 0 and net[left] > half:
        left -= 1
    right = c
    while right < len(net) - 1 and net[right] > half:
        right += 1
    # linear interpolation of the crossings
    lx = left + (half - net[left]) / (net[left + 1] - net[left]) if net[left + 1] != net[left] else left
    rx = right - (half - net[right]) / (net[right - 1] - net[right]) if net[right - 1] != net[right] else right
    width = float(rx - lx)
    if not np.isfinite(width) or width <= 0:
        return float(guess)
    return float(np.clip(width, 0.4 * guess, 4.0 * guess))


def net_peak_area(spectrum, channel, fwhm_channels, bg_channels=None, avoid_channels=()):
    """Net (background-subtracted) area of a peak from the raw counts.

    Window = channel +- 1.5 FWHM; linear background from ``bg_channels`` on
    each side. Sidebands are pushed outwards until they are clear of every
    channel in ``avoid_channels`` (other reported peaks), so a neighbouring peak
    is not mistaken for background. Returns (net, sigma_net, background, gross).
    sigma^2 = G + (n / 2m)^2 * (L + R)   (Poisson gross + background estimate).
    """
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    h = int(max(2, round(1.5 * fwhm_channels)))
    m = int(bg_channels or max(3, round(fwhm_channels)))
    clear = 1.5 * fwhm_channels
    others = [a for a in avoid_channels if abs(a - channel) > 0.5]
    lo, hi = channel - h, channel + h + 1

    def blocked(a, b):
        return any(a - clear <= o <= b + clear for o in others)

    gap_l = 0
    while lo - gap_l - m > 0 and blocked(lo - gap_l - m, lo - gap_l) and gap_l < 10 * h:
        gap_l += 1
    gap_r = 0
    while hi + gap_r + m < L and blocked(hi + gap_r, hi + gap_r + m) and gap_r < 10 * h:
        gap_r += 1
    l0, l1 = max(lo - gap_l - m, 0), max(lo - gap_l, 0)
    r0, r1 = min(hi + gap_r, L), min(hi + gap_r + m, L)
    lo, hi = max(lo, 0), min(hi, L)
    if hi <= lo or l1 <= l0 or r1 <= r0:
        return 0.0, np.inf, 0.0, 0.0
    n = hi - lo
    gross = float(np.sum(spectrum[lo:hi]))
    left_sum = float(np.sum(spectrum[l0:l1]))
    right_sum = float(np.sum(spectrum[r0:r1]))
    ml, mr = l1 - l0, r1 - r0
    # linear interpolation between sideband centres, integrated over the window
    xl, xr = (l0 + l1 - 1) / 2.0, (r0 + r1 - 1) / 2.0
    yl, yr = left_sum / ml, right_sum / mr
    xc = (lo + hi - 1) / 2.0
    frac = (xc - xl) / (xr - xl) if xr != xl else 0.5
    background = n * (yl + frac * (yr - yl))
    var_bg = n**2 * (((1 - frac) ** 2) * left_sum / ml**2 + (frac**2) * right_sum / mr**2)
    var = gross + var_bg
    return gross - background, float(np.sqrt(max(var, 1.0))), background, gross


def peak_significance(spectrum, channel, fwhm_channels):
    """Net area divided by its uncertainty, measured on the *unsmoothed* data."""
    net, sigma, _, _ = net_peak_area(spectrum, channel, fwhm_channels)
    return net / sigma if sigma > 0 and np.isfinite(sigma) else 0.0


def currie_detection_limit(background_counts):
    """Currie (1968) detection limit L_D = 2.71 + 4.65 * sqrt(B), in counts."""
    return 2.71 + 4.65 * np.sqrt(max(background_counts, 0.0))


def measure_peak(spectrum, energy, coeffs, channel=None, fwhm_channels=None, avoid_channels=()):
    """Convenience: everything about one peak measured from raw channels."""
    L = len(spectrum)
    if channel is None:
        channel = int(round(energy_to_channel(energy, coeffs, L))) if coeffs is not None else int(energy)
    guess = fwhm_channels or expected_fwhm_channels(energy, coeffs, L)
    fwhm_ch = fwhm_channels or measure_fwhm_channels(spectrum, channel, guess)
    net, sigma, bkg, gross = net_peak_area(spectrum, channel, fwhm_ch, avoid_channels=avoid_channels)
    kpc = kev_per_channel(energy, coeffs, L) if coeffs is not None else 1.0
    return {
        "channel": int(channel),
        "fwhm_channels": float(fwhm_ch),
        "fwhm_keV": float(fwhm_ch * kpc),
        "expected_fwhm_keV": expected_fwhm_kev(energy) if coeffs is not None else None,
        "net_area": float(net),
        "net_area_unc": float(sigma),
        "background": float(bkg),
        "gross": float(gross),
        "significance": float(net / sigma) if sigma > 0 and np.isfinite(sigma) else 0.0,
    }


# ---------------------------------------------------------------------------
# Detector efficiency
# ---------------------------------------------------------------------------
def default_relative_efficiency(energy_kev, power=0.9, knee_kev=60.0):
    """Generic *relative* full-energy-peak efficiency of a coaxial HPGe.

    eps(E) ~ E^-power * (1 - exp(-(E/knee)^3))
    i.e. a power-law fall-off above ~150 keV and a roll-off at low energy
    (window / dead-layer absorption). Only ratios are used, so the absolute
    scale is irrelevant. Replace with your measured efficiency curve
    whenever possible (see ``make_efficiency``).
    """
    e = np.maximum(np.asarray(energy_kev, dtype=float), 1e-3)
    return (e / 100.0) ** (-power) * (1.0 - np.exp(-((e / knee_kev) ** 3)))


def make_efficiency(efficiency=None):
    """Turns the user's efficiency spec into a callable eps(E).

    * None                      -> ``default_relative_efficiency``
    * callable                  -> used as is
    * (energies, efficiencies)  -> log-log interpolation of measured points
    """
    if efficiency is None:
        return default_relative_efficiency
    if callable(efficiency):
        return efficiency
    e_pts, eff_pts = (np.asarray(v, dtype=float) for v in efficiency)
    order = np.argsort(e_pts)
    log_e, log_eff = np.log(e_pts[order]), np.log(eff_pts[order])

    def _interp(energy_kev):
        return np.exp(np.interp(np.log(np.maximum(energy_kev, 1e-3)), log_e, log_eff))

    return _interp


def measure_structure_width(spectrum, channel, guess, scale=10.0):
    """FWHM (channels) of the *structure* around ``channel`` measured against a
    baseline taken far away (+-scale*guess). Unlike ``measure_fwhm_channels`` this
    sees broad humps (backscatter, Compton edges) that a narrow window misses.
    Returns (width, net_height); width is 0 when nothing stands above the baseline."""
    spectrum = np.asarray(spectrum, dtype=float)
    L = len(spectrum)
    reach = int(max(10, round(scale * guess)))
    lo, hi = max(0, channel - reach), min(L, channel + reach + 1)
    seg = spectrum[lo:hi]
    if len(seg) < 10:
        return 0.0, 0.0
    # light smoothing so single-channel noise does not decide the crossings
    k = max(1, int(round(guess / 2)))
    smooth = np.convolve(seg, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
    edge = max(3, len(seg) // 10)
    base = np.linspace(np.median(seg[:edge]), np.median(seg[-edge:]), len(seg))
    net = smooth - base
    c = int(np.clip(channel - lo, 0, len(seg) - 1))
    height = net[c]
    if height <= 3 * np.sqrt(max(np.mean(base), 1.0) / (2 * k + 1)):
        return 0.0, float(height)
    half = height / 2.0
    left, right = c, c
    while left > 0 and net[left] > half:
        left -= 1
    while right < len(net) - 1 and net[right] > half:
        right += 1
    return float(right - left), float(height)
