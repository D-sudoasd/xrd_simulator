"""The phase module is used to represent material phase.

Each element of the :class:`xrd_simulator.polycrystal.Polycrystal` mesh is
linked to a :class:`xrd_simulator.phase.Phase` describing things like the
lattice reference unit cell and generating Miller indices of scattering planes.
By providing a crystallographic information file (.cif), structure factors can
be computed.

Examples
--------
Here is a minimal example of how to instantiate a Phase object:

.. literalinclude:: examples/example_init_phase.py

`The .cif file used in the above example can be found here.`_

Below follows a detailed description of the Phase class attributes and
functions.

.. _The .cif file used in the above example can be found here.: https://github.com/FABLE-3DXRD/xrd_simulator/blob/main/docs/source/examples/quartz.cif?raw=true
"""
import numpy as np
from xfab import sg, tools
from xfab.tools import form_a_mat


def _miller_indices(cell, name, low, high):
    """Expand allowed families without consuming the caller's random stream.

    xfab selects the asymmetric unit and applies the extinction conditions.
    Its all-plane expansion uses random projections to identify duplicates.
    Sort exact signed triples within each family instead, including Friedel
    mates. Keep the original increasing sin(theta)/wavelength convention.
    """
    families = tools.genhkl_unique(cell, low, high, sgname=name, output_stl=True)
    if not len(families):
        return np.empty((0, 3), dtype=np.float64)

    group = sg.sg(sgname=name)
    rotations = group.rot[:group.nuniq]
    rotations = np.unique(np.concatenate((rotations, -rotations)), axis=0)
    h, k, l, stl = families.T
    representatives = families[np.lexsort((l, k, h, stl)), :3]
    # Limit the temporary arrays used for symmetry expansion and sorting.
    step = max(1, 65536 // len(rotations))
    result = []
    for start in range(0, len(representatives), step):
        rows = representatives[start:start + step]
        expanded = (rows @ rotations).swapaxes(0, 1)
        order = np.lexsort(np.moveaxis(expanded[:, :, ::-1], 2, 0))
        sorted_hkl = np.take_along_axis(expanded, order[:, :, None], axis=1)
        distinct = np.ones(sorted_hkl.shape[:2], dtype=bool)
        distinct[:, 1:] = np.any(sorted_hkl[:, 1:] != sorted_hkl[:, :-1], axis=2)
        result.append(sorted_hkl[distinct])
    return np.concatenate(result)


class Phase(object):
    """Defines properties related to a crystal class.

    The barebone Phase object holds the space group name and unit cell of the
    crystal. From this it is possible to compute a set of Miller indices for a
    given wavelength that can give diffraction. In addition, it is possible to
    compute unit cell structure factors for the hkls which is useful to model
    the scattered intensity. This will however require a CIF file.

    Parameters
    ----------
    unit_cell : list of float
        Crystal unit cell representation of the form
        ``[a, b, c, alpha, beta, gamma]``, where ``alpha``, ``beta`` and
        ``gamma`` are in units of degrees while ``a``, ``b`` and ``c`` are in
        units of angstrom.
    sgname : str
        Name of space group, e.g. ``'P3221'`` for quartz (SiO2).
    path_to_cif_file : str, optional
        Path to CIF file. Default is ``None``, in which case no structure
        factors are computed (i.e., ``structure_factors=None``).

    Attributes
    ----------
    unit_cell : list of float
        Crystal unit cell representation of the form
        ``[a, b, c, alpha, beta, gamma]``, where ``alpha``, ``beta`` and
        ``gamma`` are in units of degrees while ``a``, ``b`` and ``c`` are in
        units of angstrom.
    sgname : str
        Name of space group, e.g. ``'P3221'`` for quartz (SiO2).
    miller_indices : numpy.ndarray
        Allowable integer Miller indices ``(h, k, l)`` of shape ``(n, 3)``.
    structure_factors : numpy.ndarray
        Structure factors of allowable Miller indices (``miller_indices``)
        of shape ``(n, 2)``. ``structure_factors[i, 0]`` gives the real
        structure factor of ``hkl=miller_indices[i, :]`` while
        ``structure_factors[i, 1]`` gives the corresponding imaginary part.
    path_to_cif_file : str
        Path to CIF file.
    """

    def __init__(self, unit_cell, sgname, path_to_cif_file=None):
        self.unit_cell = unit_cell
        self.sgname = sgname

        # These are rotations in the reference coordinate system where the lattice matrix is upper triangular
        A = form_a_mat(unit_cell)
        A_inv = np.linalg.inv(A)
        sg_obj = sg.sg(sgname=sgname)
        self.rot = np.stack([A @ rotation @ A_inv for rotation in sg_obj.rot])

        self.miller_indices = None
        self.structure_factors = None
        self.path_to_cif_file = path_to_cif_file

    def _setup_diffracting_planes(
            self,
            wavelength,
            min_bragg_angle,
            max_bragg_angle):
        """Generate all Miller indices that will diffract for given conditions.

        Generates all Miller indices ``(h, k, l)`` that will diffract given
        wavelength and Bragg angle bounds. If ``self.path_to_cif_file`` is not
        ``None``, structure factors are computed in addition to the hkls.

        Parameters
        ----------
        wavelength : float
            X-ray wavelength in units of angstrom.
        min_bragg_angle : float
            Minimum Bragg angle, in radians, allowed during diffraction.
        max_bragg_angle : float
            Maximum Bragg angle, in radians, allowed during diffraction.

        Notes
        -----
        Systematic absences are applied during enumeration. Where a CIF
        is present, the caller can also filter on the paired intensities.
        A failed read or computation leaves the previous pair intact.
        """
        wavelength = float(wavelength)
        if not np.isfinite(wavelength) or wavelength <= 0:
            raise ValueError("wavelength must be finite and positive")
        angles = np.array([float(min_bragg_angle), float(max_bragg_angle)])
        if not np.isfinite(angles).all() or not 0 <= angles[0] <= angles[1]:
            raise ValueError("Bragg angle bounds must be finite, non-negative and ordered")
        low, high = np.sin(angles) / wavelength
        if not np.isfinite(high) or high < low:
            raise ValueError("Invalid reciprocal-space limits")
        miller_indices = _miller_indices(self.unit_cell, self.sgname, low, high)
        self._set_structure_factors(miller_indices)

    def _set_structure_factors(self, miller_indices):
        """Publish the new rows only after their factors have been computed."""
        factors = None
        if self.path_to_cif_file is not None:
            from xrd_simulator.structure_factors import compute_structure_factors_batch

            factors = compute_structure_factors_batch(
                miller_indices, self.unit_cell, self.sgname, self.path_to_cif_file
            )
            if factors.shape != (len(miller_indices), 2) or not np.isfinite(factors).all():
                raise ValueError("Expected one finite complex factor per Miller index")

        self.miller_indices, self.structure_factors = miller_indices, factors
