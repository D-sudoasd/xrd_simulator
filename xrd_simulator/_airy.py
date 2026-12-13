"""Finite Airy profiles on an integer pixel grid, independent of batch padding."""

from functools import lru_cache

import numpy as np
import torch
from scipy.special import j1


def workspace_per_peak(radius):
    """Base storage in bytes, before accounting for deposit intermediates."""
    return 32.0 * (2 * radius + 1) ** 2


def radii_for(widths, sigma, threshold, gaussian_radius):
    """Square support per first-zero radius in pixels, before energy cropping."""
    if not np.all(np.isfinite(widths) & (widths >= 0)):
        raise ValueError("Airy first-zero radii must be finite and non-negative")
    # Suppress one-ulp roundoff at integer bounds after unit conversion.
    extent = 4 * np.minimum(32, widths)
    radii = np.ceil(np.nextafter(extent, 0)).clip(8, 128).astype(np.int64)
    if threshold == 0:
        radii.fill(128)
    elif sigma > 0:
        # Preserve the existing Gaussian tail test and 128-pixel Airy limit.
        while True:
            grow = (radii < 128) & (np.exp(-radii**2 / (2 * sigma**2)) >= threshold / 2)
            if not np.any(grow):
                break
            radii[grow] = np.minimum(128, 2 * radii[grow])
    radii[widths < 0.5] = gaussian_radius
    return radii


@lru_cache(maxsize=16)
def _octant(radius):
    # In each square shell i keep only (i, 0)...(i, i). Reflection gives
    # four copies on the axes and diagonals, eight elsewhere, one at (0, 0).
    i, j = np.tril_indices(radius + 1)
    multiplicity = np.where((j == 0) | (i == j), 4, 8)
    multiplicity[0] = 1
    return i, j, np.hypot(i, j), multiplicity


def kernels(widths, radii, sigma, threshold, gaussian_kernel):
    """Sample J1 in float64, then expand the compact profiles on the target device."""
    device = gaussian_kernel.device
    if not len(widths):
        return gaussian_kernel.new_empty((0, 1, 0, 0))
    i, j, distance, copies = _octant(int(radii.max()))
    narrow = widths < 0.5
    # Avoid evaluating J1 at zero. The squared jinc limit at the origin is 1.
    x = 3.8317 * distance / np.where(narrow, 1.0, widths)[:, None]
    x[:, 0] = 1.0
    profiles = (2 * j1(x) / x) ** 2
    profiles[:, 0] = 1.0
    damp = (widths < sigma) & ~narrow
    if np.any(damp):
        profiles[damp] *= np.exp(-(distance**2) / (2 * sigma**2))
    if np.any(narrow):
        kernel = gaussian_kernel.detach().cpu().numpy()
        c = len(kernel) // 2
        inside = i <= c
        samples = np.zeros_like(distance)
        samples[inside] = kernel[c + i[inside], c + j[inside]]
        profiles[narrow] = samples

    # Normalize on each peak's own support. A wider neighbor must not change
    # the normalization, crop, or sub-pixel origin of a narrower peak.
    profiles[i > radii[:, None]] = 0
    shells = np.arange(int(radii.max()) + 1)
    starts = shells * (shells + 1) // 2
    energy = np.add.reduceat(profiles * copies, starts, axis=1).cumsum(axis=1)
    total = energy[:, -1:]
    profiles /= total
    # Do not renormalize after the threshold crop or detector-edge clipping.
    if threshold:
        crop = (energy < total * (1 - threshold)).sum(axis=1)
        radii = np.minimum(radii, np.maximum(1, crop))
        profiles[i > radii[:, None]] = 0

    r = int(radii.max())
    count = (r + 1) * (r + 2) // 2
    packed = torch.as_tensor(np.ascontiguousarray(profiles[:, :count]), device=device)
    axis = torch.arange(-r, r + 1, device=device).abs()
    major = torch.maximum(axis[:, None], axis)
    minor = torch.minimum(axis[:, None], axis)
    indices = major * (major + 1) // 2 + minor
    return packed.index_select(1, indices.flatten()).view(-1, 1, 2 * r + 1, 2 * r + 1)
