from __future__ import annotations

import torch
import numpy as np


def _lorentz(
    k_in: torch.Tensor, k_out: torch.Tensor, rot_axis: torch.Tensor
) -> torch.Tensor | float:
    """Compute the Lorentz intensity factor for all reflections.

    This function calculates the Lorentz factor for X-ray diffraction based on
    the incident beam direction, scattered wave vectors, and rotation axis.

    Parameters
    ----------
    k_in : torch.Tensor
        Incident beam direction vector with shape (3,)
    k_out : torch.Tensor
        Scattered wave vectors with shape (N, 3) or (3,)
    rot_axis : torch.Tensor
        Rotation axis vector with shape (3,)

    Returns
    -------
    torch.Tensor | float
        Lorentz factors for each reflection with shape (N,) or a single float.
        Returns infinity for geometrically impossible reflections.

    Examples
    --------
    >>> k_in = torch.tensor([1., 0., 0.])
    >>> k_out = torch.tensor([[0.5, 0.5, 0.], [0.2, 0.3, 0.1]])
    >>> rot_axis = torch.tensor([0., 0., 1.])
    >>> _lorentz(k_in, k_out, rot_axis)
    tensor([2.0000, 3.3333])

    Notes
    -----
    For scattering vector q = k_out - k_in, the factor is the squared
    incident wavenumber divided by the absolute scalar triple product of
    the incident vector, the unit rotation axis and q.
    """

    # re-shape if single vector is given
    kp = k_out.reshape(-1, 3) if k_out.dim() == 1 else k_out

    k_norm = torch.linalg.norm(k_in)
    q = kp - k_in
    normal = torch.linalg.cross(k_in, rot_axis)
    one_over_l = torch.abs(torch.matmul(normal, q.T) * (1 / k_norm**2))
    tol = 1 / np.sin(np.deg2rad(0.5))
    result = (1 / one_over_l).masked_fill(one_over_l > tol, float("inf"))
    # Preserve the reflection axis for (1, 3) input. Only (3,) is a scalar case.
    return result[0] if k_out.ndim == 1 else result


def _polarization(k_out: torch.Tensor, pol_vec: torch.Tensor) -> torch.Tensor | float:
    """Compute the Polarization intensity factor for all reflections.

    This function calculates the polarization factor for X-ray diffraction based on
    the polarization vector of the incident beam and the scattered wave vectors.

    Parameters
    ----------
    k_out : torch.Tensor
        Scattered wave vectors with shape (N, 3) or (3,)
    pol_vec : torch.Tensor
        Polarization vector with shape (3,)


    Returns
    -------
    torch.Tensor | float
        Polarization factors for each reflection with shape (N,) or a single float

    Examples
    --------
    >>> k_out = torch.tensor([[0.5, 0.5, 0.], [0., 0.3, 0.7]])
    >>> pol_vec = torch.tensor([0., 0., 1.])
    >>> _polarization(k_out, pol_vec)
    tensor([1.0000, 0.1552])

    Notes
    -----
    The polarization factor is calculated as :math:`1 - (\\vec{p} \\cdot \\hat{k})^2`,
    where :math:`\\vec{p}` is the polarization vector and :math:`\\hat{k}` is the
    normalized scattered wave vector.
    """
    kp = k_out.reshape(-1, 3) if k_out.dim() == 1 else k_out
    # Normalize each k_out vector
    kp_norm = kp / torch.linalg.norm(kp, dim=1).reshape(-1, 1)
    # Calculate dot product between pol_vec and each normalized k_out
    dot_products = torch.matmul(kp_norm, pol_vec)
    return 1 - dot_products**2


def _scherrer(
    volumes: torch.Tensor, two_theta: torch.Tensor, wavelength: float, K: float = 0.9
) -> torch.Tensor:
    """Calculate Scherrer peak broadening FWHM.

    Parameters
    ----------
    volumes : torch.Tensor
        Crystallite volumes in cubic microns.
    two_theta : torch.Tensor
        Scattering angles in radians.
    wavelength : float
        X-ray wavelength in Angstroms.
    K : float, optional
        Scherrer shape factor. Default is 0.9 for spherical crystallites.

    Returns
    -------
    torch.Tensor
        Peak FWHM in radians.
    """

    crystallite_size = (
        2.0 * (3 * volumes / (4 * np.pi)) ** (1 / 3) * 10_000
    )  # Convert microm to Angstroms
    return K * wavelength / (crystallite_size * torch.cos(two_theta / 2))
