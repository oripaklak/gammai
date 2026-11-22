"""Energy-calibration helpers shared by the spectrum-analysis tools.

Moved here from ``utils/helpers.py`` so the spectrum-analysis package has no
dependency on torch / the training code.
"""

import json
import os

import numpy as np

DEFAULT_BOUNDS_PATH = "data/global_calib_bounds.json"


def _load_bounds(bounds_path=None):
    if bounds_path is None:
        bounds_path = DEFAULT_BOUNDS_PATH
    if not os.path.exists(bounds_path):
        raise FileNotFoundError(f"Calibration bounds file not found at: {bounds_path}")
    with open(bounds_path, "r") as f:
        bounds = json.load(f)
    return np.array(bounds["calib_min"]), np.array(bounds["calib_max"])


def normalize_coeffs(coeffs, bounds_path=None):
    """Applies independent Min-Max scaling to the 4 calibration parameters."""
    calib_min, calib_max = _load_bounds(bounds_path)
    denominator = np.where(calib_max - calib_min == 0, 1e-9, calib_max - calib_min)
    return (coeffs - calib_min) / denominator


def unnormalize_coeffs(norm_coeffs, bounds_path=None):
    """Reverses the Min-Max scaling for the calibration parameters."""
    calib_min, calib_max = _load_bounds(bounds_path)
    return norm_coeffs * (calib_max - calib_min) + calib_min


def compute_energies(coeffs, num_channels):
    """Evaluates polynomial calibration coefficients (c0 + c1*ch + c2*ch^2 + ...)
    while enforcing:
    1. Strictly non-negative energy values (E >= 0.0).
    2. Monotonic non-decreasing progression across channels.

    Any polynomial order >= 1 is accepted (previously only exactly 4
    coefficients were used and anything else silently fell back to channels).
    """
    channels = np.arange(num_channels)
    if coeffs is not None and len(coeffs) >= 2:
        energies = np.polyval(np.asarray(coeffs, dtype=float)[::-1], channels)
    else:
        energies = channels.astype(np.float32)

    energies = np.maximum(energies, 0.0)
    energies = np.maximum.accumulate(energies)
    return energies


def resolve_calibration(calib_coeffs, bounds_path=None):
    """Returns raw (physical) calibration coefficients, or None.

    * ``bounds_path is None``  -> ``calib_coeffs`` are already raw keV coefficients.
    * ``bounds_path`` given    -> ``calib_coeffs`` are min-max normalised and are
      un-normalised with that bounds file (errors are raised, not swallowed).

    The previous behaviour ("try to un-normalise with data/global_calib_bounds.json,
    silently fall back to raw on failure") un-normalised *raw* coefficients a
    second time whenever that default bounds file existed.
    """
    if calib_coeffs is None:
        return None
    coeffs = np.asarray(calib_coeffs, dtype=float)
    if bounds_path is not None:
        coeffs = unnormalize_coeffs(coeffs, bounds_path=bounds_path)
    return coeffs


def channel_to_energy(channel, coeffs, num_channels):
    """Energy (keV) at a (possibly fractional) channel."""
    x_axis = compute_energies(coeffs, num_channels)
    return float(np.interp(channel, np.arange(num_channels), x_axis))


def energy_to_channel(energy, coeffs, num_channels):
    """Fractional channel at a given energy (inverse of the calibration)."""
    x_axis = compute_energies(coeffs, num_channels)
    return float(np.interp(energy, x_axis, np.arange(num_channels)))


def kev_per_channel(energy, coeffs, num_channels):
    """Local calibration slope dE/dch (keV/channel) around ``energy``."""
    ch = energy_to_channel(energy, coeffs, num_channels)
    lo = channel_to_energy(max(ch - 1.0, 0.0), coeffs, num_channels)
    hi = channel_to_energy(min(ch + 1.0, num_channels - 1.0), coeffs, num_channels)
    span = (min(ch + 1.0, num_channels - 1.0) - max(ch - 1.0, 0.0)) or 1.0
    return max((hi - lo) / span, 1e-9)
