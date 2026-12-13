"""Complex X-ray structure factors for ordered Miller indices on CPU or CUDA.

Prepare the asymmetric unit once and process consecutive reflections in
bounded blocks. Phase and displacement factors use double precision.
"""

from __future__ import annotations

from functools import lru_cache
from io import BytesIO
from os import PathLike
from pathlib import Path

import numpy as np
import torch
from xfab import atomlib, sg as xfab_sg, tools as xfab_tools, structure as xfab_structure
from xrd_simulator import utils


# ------------------------------------------------------------------ #
# Internal helpers
# ------------------------------------------------------------------ #

def _sintl_batch(unit_cell: list[float], hkl: torch.Tensor) -> torch.Tensor:
    """Vectorised sin(θ)/λ for all hkl at once.

    Parameters
    ----------
    unit_cell : list of float
        ``[a, b, c, alpha, beta, gamma]`` (degrees for angles).
    hkl : torch.Tensor
        Integer Miller indices, shape ``(n, 3)``.

    Returns
    -------
    torch.Tensor
        ``sin(θ)/λ`` for each reflection, shape ``(n,)``.
    """
    a, b, c = float(unit_cell[0]), float(unit_cell[1]), float(unit_cell[2])
    calp = np.cos(np.radians(float(unit_cell[3])))
    cbet = np.cos(np.radians(float(unit_cell[4])))
    cgam = np.cos(np.radians(float(unit_cell[5])))

    h = hkl[:, 0].double()
    k = hkl[:, 1].double()
    l = hkl[:, 2].double()

    part1 = (
        (h * h / a**2) * (1 - calp**2)
        + (k * k / b**2) * (1 - cbet**2)
        + (l * l / c**2) * (1 - cgam**2)
        + 2 * h * k * (calp * cbet - cgam) / (a * b)
        + 2 * h * l * (calp * cgam - cbet) / (a * c)
        + 2 * k * l * (cbet * cgam - calp) / (b * c)
    )
    part2 = 1 - (calp**2 + cbet**2 + cgam**2) + 2 * calp * cbet * cgam

    return torch.sqrt(part1) / (2 * np.sqrt(part2))


def _form_factors_batch(coeffs: torch.Tensor, stl: torch.Tensor) -> torch.Tensor:
    """Evaluate atomic scattering factors for one block of reflections."""
    a_coef = coeffs[:, :4]       # (n_atoms, 4)
    b_coef = coeffs[:, 4:8]      # (n_atoms, 4)
    c_coef = coeffs[:, 8]        # (n_atoms,)

    stl2 = (stl * stl).unsqueeze(0).unsqueeze(2)  # (1, n_hkl, 1)
    # a_coef: (n_atoms, 1, 4),  b_coef: (n_atoms, 1, 4)
    gauss = a_coef.unsqueeze(1) * torch.exp(-b_coef.unsqueeze(1) * stl2)
    # gauss: (n_atoms, n_hkl, 4) -> sum over 4
    ff = gauss.sum(dim=2) + c_coef.unsqueeze(1)  # (n_atoms, n_hkl)
    return ff


def _uij_to_betaij(adp: list[float], unit_cell: list[float]) -> np.ndarray:
    """Convert anisotropic U to beta matrix (mirrors xfab.structure.Uij2betaij)."""
    U = np.array([
        [adp[0], adp[5], adp[4]],
        [adp[5], adp[1], adp[3]],
        [adp[4], adp[3], adp[2]],
    ])
    cellstar = xfab_tools.cell_invert(unit_cell)
    betaij = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            betaij[i, j] = 2 * np.pi**2 * cellstar[i] * cellstar[j] * U[i, j]
    return betaij


def _block_length(device, n_atoms, n_sym):
    """Bound temporary float64 arrays, including phase and rotated ADP products."""
    report = utils.return_device_memory(device)
    limit = (256 if device.type == "cuda" else 64) << 20
    if report["available_gb"]:
        limit = min(limit, int(report["free_gb"] * (1 << 30) / 4))
    else:
        limit = 32 << 20
    per_row = 8 * (4 * n_atoms * n_sym + 12 * n_sym + 24 * n_atoms + 48)
    return max(1, limit // per_row)


def _read_model(source, reader):
    factory = xfab_structure.build_atomlist()
    factory.CIFread(ciffile=None, cifblkname=None, cifblk=reader(source))
    return factory.atomlist


@lru_cache(maxsize=4)
def _small_model(content, reader):
    # Cache only the parsed CPU model, never device tensors or calculated
    # amplitudes. _Sites treats the parsed atom records as read-only.
    return _read_model(BytesIO(content), reader)


def _model(source):
    """Read a fresh snapshot every time, including same-size replacements."""
    if isinstance(source, (str, PathLike)):
        path = Path(source)
        if path.is_file():
            limit = 128 << 10
            with path.open("rb") as stream:
                content = stream.read(limit + 1)
                if len(content) <= limit:
                    return _small_model(content, utils._cif_open)
                stream.seek(0)
                return _read_model(stream, utils._cif_open)
        source = str(source)
    return _read_model(source, utils._cif_open)


class _Sites:
    """Device-local constants for one CIF read, never reused across files."""

    def __init__(self, cell, group, model, device):
        def tensor(data):
            return torch.as_tensor(np.asarray(data), dtype=torch.float64, device=device)

        atoms = model.atom
        if not atoms:
            raise ValueError("No atom sites found in CIF")
        # Preserve the summation order within each displacement model.
        simple = [a for a in atoms if a.adp_type != "Uani"]
        aniso = [a for a in atoms if a.adp_type == "Uani"]
        atoms = simple + aniso
        self.cell = cell
        self.count = len(simple)
        self.coefficients = tensor([atomlib.formfactor[a.atomtype] for a in atoms])
        self.weights = tensor([a.occ * a.symmulti / group.nsymop for a in atoms])[:, None]
        correction = [model.dispersion.get(a.atomtype) for a in atoms]
        self.dispersion = tensor([(0, 0) if v is None else v for v in correction])
        self.uiso = tensor([a.adp if a.adp_type == "Uiso" else 0 for a in simple])[:, None]
        rot = tensor(group.rot)
        positions = tensor([a.pos for a in atoms])
        self.sites = torch.einsum("sjk,ak->asj", rot, positions) + tensor(group.trans)
        self.anisotropic = []
        for atom in aniso:
            beta = tensor(_uij_to_betaij(atom.adp, cell))
            self.anisotropic.append(rot @ beta @ rot.transpose(1, 2))

    def evaluate(self, hkl):
        """Accumulate real and imaginary amplitudes in the requested row order."""
        stl = _sintl_batch(self.cell, hkl)
        real = _form_factors_batch(self.coefficients, stl) + self.dispersion[:, 0:1]
        imag = self.dispersion[:, 1:2]
        n = self.count
        if n:
            # Isotropic damping is constant across symmetry operations.
            damping = torch.exp(-8 * np.pi**2 * self.uiso * stl.square())
            w = self.weights[:n] * damping
            phase = 2 * np.pi * (self.sites[:n] @ hkl.T)
            cosine = phase.cos().sum(dim=1)
            sine = phase.sin().sum(dim=1)
            freal = (w * (cosine * real[:n] - sine * imag[:n])).sum(dim=0)
            fimag = (w * (sine * real[:n] + cosine * imag[:n])).sum(dim=0)
            del phase
        else:
            freal = hkl.new_zeros(len(hkl))
            fimag = hkl.new_zeros(len(hkl))

        # For anisotropic sites the damping depends on the symmetry operation.
        for i, beta in enumerate(self.anisotropic, start=n):
            quad = torch.einsum("shk,hk->sh", hkl @ beta, hkl)
            damping = torch.exp(-quad)
            phase = 2 * np.pi * (self.sites[i] @ hkl.T)
            cosine, sine = phase.cos(), phase.sin()
            freal += self.weights[i] * (damping * (cosine * real[i] - sine * imag[i])).sum(dim=0)
            fimag += self.weights[i] * (damping * (sine * real[i] + cosine * imag[i])).sum(dim=0)
        return torch.stack((freal, fimag), dim=1)


def compute_structure_factors_batch(
    miller_indices: np.ndarray,
    unit_cell: list[float],
    sgname: str,
    path_to_cif_file: str,
    device: torch.device | None = None,
) -> np.ndarray:
    """Compute real and imaginary amplitudes for each hkl in bounded blocks.

    Parameters
    ----------
    miller_indices : numpy.ndarray
        Integer Miller indices, shape ``(n, 3)``.
    unit_cell : list of float
        ``[a, b, c, alpha, beta, gamma]`` (Å / degrees).
    sgname : str
        Space group symbol, e.g. ``'P3221'``.
    path_to_cif_file : str
        Path to a CIF file from which atom positions, occupancies,
        displacement parameters and (optionally) dispersion corrections
        are read. Local files are read on each call. Up to four parsed
        models from files of at most 128 KiB are retained by content.
    device : torch.device or None, optional
        Torch device (``'cpu'``, ``'cuda'``, …).  ``None`` selects the
        device returned by :func:`xrd_simulator.cuda.get_selected_device`.

    Returns
    -------
    numpy.ndarray
        Structure factors of shape ``(n, 2)`` where column 0 is the real
        part and column 1 the imaginary part.
    """
    if device is None:
        from xrd_simulator.cuda import get_selected_device

        device = get_selected_device()
    device = torch.device(device)
    # Validate on the originating device to avoid an extra CUDA round trip.
    if torch.is_tensor(miller_indices):
        raw = miller_indices.detach()
        valid = (
            raw.dtype != torch.bool and not raw.is_complex()
            and (torch.isfinite(raw) & (raw == raw.round())).all()
        )
    else:
        raw = np.asarray(miller_indices)
        valid = raw.dtype.kind in "iuf" and np.isfinite(raw).all() and np.array_equal(raw, np.rint(raw))
        # Even a C-contiguous one-row view can retain a negative stride.
        if not raw.flags.writeable or any(s < 0 for s in raw.strides):
            raw = raw.copy(order="C")
    if raw.ndim != 2 or raw.shape[1] != 3 or not valid:
        raise ValueError("Miller indices must be finite integers with shape (n, 3)")
    hkl = torch.as_tensor(raw, dtype=torch.float64, device=device)

    model = _model(path_to_cif_file)
    group = xfab_sg.sg(sgname=sgname)
    sites = _Sites(unit_cell, group, model, device)
    step = _block_length(device, len(model.atom), group.nsymop)
    result = hkl.new_empty((len(hkl), 2))
    first = 0
    while first < len(hkl):
        last = min(first + step, len(hkl))
        try:
            result[first:last] = sites.evaluate(hkl[first:last])
        except torch.cuda.OutOfMemoryError:
            # Another process may have used memory since the capacity query.
            if device.type != "cuda" or last - first == 1:
                raise
            step = (last - first) // 2
            continue
        first = last
    values = result.cpu().numpy()
    if not np.isfinite(values).all():
        raise ValueError("Non-finite complex structure factor")
    return values
