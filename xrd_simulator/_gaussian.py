"""Bounded, device-local rasterization of finite Gaussian footprints."""

import numpy as np
import torch


def _bounds(shape, centers, precision, cutoff):
    """Project the ellipse onto both detector axes, then clip to the panel."""
    # Only the symmetric part contributes to d.T @ precision @ d.
    a = precision[:, 0, 0]
    b = precision[:, 0, 1] * 0.5 + precision[:, 1, 0] * 0.5
    c = precision[:, 1, 1]
    diagonal = torch.stack((a, c), dim=1).sqrt()
    correlation = b / diagonal[:, 0] / diagonal[:, 1]
    # Factor the determinant to avoid a*c overflow. A positive definite
    # precision matrix has positive diagonal and |correlation| < 1.
    remainder = (1 - correlation) * (1 + correlation)
    if not ((remainder > 0) & torch.isfinite(diagonal).all(dim=1)).all():
        raise ValueError("Gaussian concentration must be finite and positive definite")
    # The axis extrema are sqrt(cutoff * diag(inverse(precision))).
    extent = (cutoff.sqrt() / remainder.sqrt())[:, None] / diagonal

    def clip(pixels):
        z, y = pixels.unbind(dim=1)
        return torch.stack((z.clamp(0, shape[0]), y.clamp(0, shape[1])), dim=1).long()

    # Include boundary pixels here. The strict intensity test is applied below.
    lower = clip((centers - extent).floor())
    upper = clip((centers + extent).ceil() + 1)
    sizes = upper - lower
    lengths = sizes[:, 0] * sizes[:, 1]
    lengths = torch.where(cutoff > 0, lengths, 0)
    ends = lengths.cumsum(dim=0)
    boxes = torch.stack((ends - lengths, sizes[:, 1], lower[:, 0], lower[:, 1]), dim=1)
    return ends, boxes, a, b, c


def _render_cpu_boxes(frame, ends, boxes, params, block):
    """Accumulate broad spots one at a time into a shared view of the CPU panel."""
    sizes = ends - boxes[:, 0]
    active = np.flatnonzero(sizes)
    # Parallel tensor gathers stay competitive for larger spots with more
    # CPU threads. Count only spots that intersect the panel. A single box
    # above the pixel budget requires the chunked tensor path as well.
    crossover = 768 * min(torch.get_num_threads(), 8)
    if ends[-1] < crossover * active.size or sizes.max() > block:
        return False
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        for i in active:
            _, width, top, left = boxes[i]
            bottom = top + sizes[i] // width
            right = left + width
            z0, y0, a, b, c, scale, limit = params[i]
            dz = np.arange(top, bottom)[:, None] - z0
            dy = np.arange(left, right) - y0
            arg = dz * (a * dz + b * dy) + dy * (b * dz + c * dy)
            arg[~(arg < limit)] = np.inf
            np.negative(arg, out=arg)
            np.exp(arg, out=arg)
            arg *= scale
            frame[top:bottom, left:right] += arg
    return True


def render(shape, centers, scales, precision, cutoff, patch_size, workspace_bytes):
    """Sum only the pixels inside each clipped support, even if a box spans chunks."""
    n = len(centers)
    if centers.shape != (n, 2) or precision.shape != (n, 2, 2):
        raise ValueError("Expected centers (N, 2) and concentration tensors (N, 2, 2)")
    if scales.shape != (n,) or cutoff.shape != (n,):
        raise ValueError("Expected one scale and one threshold per Gaussian")
    if patch_size < 1 or int(patch_size) != patch_size:
        raise ValueError("patch_size must be a positive integer")
    device = centers.device
    values = centers, scales, precision, cutoff
    if any(x.device != device or x.is_complex() for x in values):
        raise ValueError("Gaussian inputs must be real tensors on the same device")
    frame = torch.zeros(shape, device=device)
    if not n:
        return frame
    centers, scales, precision, cutoff = (x.to(dtype=torch.float64) for x in values)
    valid = torch.isfinite(centers).all(dim=1) & torch.isfinite(scales)
    if not (valid & torch.isfinite(cutoff) & (cutoff >= 0)).all():
        raise ValueError("Expected finite coordinates and intensities and a non-negative finite threshold")

    ends, boxes, a, b, c = _bounds(shape, centers, precision, cutoff)
    params = torch.stack((centers[:, 0], centers[:, 1], a, b, c, scales, cutoff), dim=1)
    total = int(ends[-1])
    # 64-bit coordinates, gathered parameters and expression temporaries.
    # A single wide spot is split as well; no grid scales as N * H * W.
    block = max(1, min(int(patch_size) ** 2 * 1024, workspace_bytes // 256))
    # A CPU NumPy view saves per-pixel searches on broad supports. Small
    # spots cost more in loop overhead. Keep derivatives in torch.
    if (
        device.type == "cpu" and total >= max(8192, 256 * n)
        and frame.dtype == torch.float64
        and not params.requires_grad
        and torch.autograd.forward_ad.unpack_dual(params).tangent is None
    ):
        if _render_cpu_boxes(frame.numpy(), ends.numpy(), boxes.numpy(), params.numpy(), block):
            return frame

    for first in range(0, total, block):
        pixels = torch.arange(first, min(total, first + block), device=device)
        spot = torch.searchsorted(ends, pixels, right=True)
        offset, width, top, left = boxes.index_select(0, spot).unbind(dim=1)
        local = pixels - offset
        row = torch.div(local, width, rounding_mode="floor")
        z, y = top + row, left + (local - row * width)
        z0, y0, a, b, c, scale, limit = params.index_select(0, spot).unbind(dim=1)
        dz, dy = z - z0, y - y0
        arg = dz * (a * dz + b * dy) + dy * (b * dz + c * dy)
        strength = torch.where(arg < limit, scale * torch.exp(-arg), 0.0)
        frame.view(-1).index_add_(0, z * shape[1] + y, strength.to(frame.dtype))
    return frame
