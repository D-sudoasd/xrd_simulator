import time
from numbers import Integral

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor
from xfab.tools import form_b_mat

from xrd_simulator.beam import GaussianBeam
from xrd_simulator.detector import Detector, _workspace_bytes
from xrd_simulator.laue import _get_diffraction_arcsegment, _project_misorientation_tensor
from xrd_simulator.motion import RigidBodyMotion
from xrd_simulator.phase import Phase
from xrd_simulator.scattering_factors import _polarization
from xrd_simulator.utils import ensure_torch


def _stack(values):
    """Transfer arrays in a single block and accept existing tensors on the device."""
    if any(torch.is_tensor(x) for x in values):
        return torch.stack([ensure_torch(x) for x in values])
    return ensure_torch(np.stack(values))


def _precision(covariance, name):
    if covariance.shape[1:] != (3, 3):
        raise ValueError(f"{name} must have shape (3, 3) for each grain")
    symmetric = torch.isclose(covariance, covariance.transpose(1, 2), rtol=1e-10, atol=1e-16)
    factor, info = torch.linalg.cholesky_ex(covariance)
    if not (symmetric.all() & torch.isfinite(covariance).all() & (info == 0).all()):
        raise ValueError(f"{name} must be finite, symmetric and positive definite")
    return torch.cholesky_inverse(factor)


def _reflections(transforms, hkl_vectors, incident, wavelength, tolerance, capacity):
    """Yield matching grain and plane indices without materializing every pair."""
    planes = len(hkl_vectors)
    if not planes:
        return
    # Use complete rows where possible. If even one row is too large,
    # split the planes of a single grain, preserving grain-major order.
    step = max(1, capacity // planes)
    for g in range(0, len(transforms), step):
        for h in range(0, planes, capacity):
            vectors = hkl_vectors[h:h + capacity] @ transforms[g:g + step].transpose(1, 2)
            norms = torch.linalg.vector_norm(vectors, dim=2)
            sine = norms * wavelength / (4 * torch.pi)
            deviation = (vectors @ incident) / norms + sine
            row, col = torch.where((sine <= 1) & (deviation.abs() < tolerance))
            if len(row):
                yield row + g, col + h, vectors[row, col]


class GaussianSubgrain:
    """A `subgrain` has a 3D-gaussian density distribution and a narrow (<=0.1 rad) 3D
    orientation distribution function.

    Attributes
    ----------
    phase : Phase
        Object representing the crystal structure of the grain.
    position : torch.Tensor | np.array
        Position of the grain centroid, shape ``(3,)``
    shape_tensor : torch.Tensor | np.array
        Covariance tensor of the real-space grain shape. ``(3, 3,)``.
    orientation : torch.Tensor | np.array
        Orientation of the centroid of the ODF as a rotation matrix, shape ``(3, 3,)``
    misorientation_tensor : torch.Tensor | np.array
        Covariance tensor of the grain orientation in the left-hand tangent space. 
        aka. laboratory coordinates, shape ``(3, 3,)``
    strain_tensor : torch.Tensor | np.array
        Strain tensor in laboratory coordinates, shape ``(3, 3,)``
    """

    def __init__(self,
        phase: Phase,
        position: npt.NDArray | Tensor = np.array([0, 0, 0]), 
        shape_tensor: npt.NDArray | Tensor = np.eye(3),
        orientation: npt.NDArray | Tensor = np.eye(3), # 3by3 Rotation matrix.
        misorientation_tensor: npt.NDArray | Tensor = 0.0175**2 * np.eye(3), # Default one degree isotropic
        strain_tensor: npt.NDArray | Tensor = np.zeros((3, 3,)),
    ):
        
        self.phase = phase
        self.position = position
        self.shape_tensor = shape_tensor
        self.orientation = orientation
        self.misorientation_tensor = misorientation_tensor
        self.strain_tensor = strain_tensor

class GaussianPolycrystal:
    """ Colection of ``GaussianSubgrain`` object representing a polycrystalline sample.
    Variables ``max_grain_size`` and ``max_misorientation`` can be supplied to speed up
    diffraction calculations.
    """

    def __init__(self,
        grain_list: list[GaussianSubgrain],
        max_grain_size: float = 1000.0,
        max_misorientation: float = 0.1, 
    ):
        
        phases_list = list(set([grain.phase for grain in grain_list]))
        n_phases = len(phases_list)

        if not n_phases == 1:
            raise NotImplementedError('Multi-phase object has not been implemented yet.')

        self.n_grains = len(grain_list)
        self.max_grain_size = max_grain_size
        self.max_misorientation = max_misorientation
        self.phase = phases_list[0]

        self.positions = _stack([grain.position for grain in grain_list])
        self.orientaions = _stack([grain.orientation for grain in grain_list])
        self.strains = _stack([grain.strain_tensor for grain in grain_list])
        self.shape_concentration_tensors = _precision(
            _stack([grain.shape_tensor for grain in grain_list]), "shape_tensor"
        )
        self.misori_concentration_tensors = _precision(
            _stack([grain.misorientation_tensor for grain in grain_list]), "misorientation_tensor"
        )

    def diffract(
        self,
        beam: GaussianBeam,
        detector: Detector,
        sample_orientation: npt.NDArray | Tensor = np.eye(3),
        sample_translation: npt.NDArray | Tensor = np.zeros(3),
        sample_rotation_during_exposure: npt.NDArray | Tensor = np.zeros(3),
        verbose=False,
        threshold = 6.0,
        peaks_batch_size = 20000,
    ):
        """ Render a single diffraction pattern.

        Parameters
        ----------
        beam : GaussianBeam
            Object representing the x-ray beam hitting the crystal.
        detector : Detector
            Object representing the x-ray detector.
        sample_orientation : NDArray, optional
            3-by-3 Rotation matrix representing the orientation of the sample
        sample_translation : NDArray, optional
            3-vector representing the translation of the sample. (the sample is first
            rotated about the origin, then translated)
        sample_rotation_during_exposure : NDArray, optional
            3-vector representing a small rotation carried out during the measurement
        verbose : bool, optional
            If true, print timing information.
        threshold : float, optional
            Non-negative log-intensity cutoff for partiality and pixel support.
        peaks_batch_size : int, optional
            Maximum number of reflections per projection batch.
        """

        if not isinstance(peaks_batch_size, Integral) or peaks_batch_size < 1:
            raise ValueError("peaks_batch_size must be a positive integer")
        if not np.isfinite(threshold) or threshold < 0:
            raise ValueError("threshold must be finite and non-negative")
        if verbose:
            t0 = time.perf_counter()

        # X_lab = R @ X_sample + t. Positions need both parts of the inverse
        # transform; incident, polarization and detector axes need only R.T.
        rotation = ensure_torch(sample_orientation)
        translation = ensure_torch(sample_translation)
        incident = rotation.T @ beam.xray_dir
        polarization = rotation.T @ beam.polarization_vector
        origin = rotation.T @ (detector.pixel_coordinates[0, 0] - translation)
        normal = rotation.T @ detector.normal
        axes = torch.stack((detector.zdhat, detector.ydhat)) @ rotation
        pitch = torch.stack((detector.pixel_size_z, detector.pixel_size_y))
        pixel_axes = axes / pitch[:, None]

        positions, shapes, beam_scale, hit = beam._intersect(
            self.positions, self.shape_concentration_tensors, rotation, translation,
            self.max_grain_size, threshold=threshold,
        )
        image = positions.new_zeros(detector.shape)
        if not len(positions):
            return image
        exposure = rotation.T @ ensure_torch(sample_rotation_during_exposure)
        spread = torch.linalg.inv(
            torch.linalg.inv(self.misori_concentration_tensors[hit]) + torch.outer(exposure, exposure)
        )
        if verbose:
            print(f"Beam-grain intersection took {time.perf_counter() - t0:.4g} s.")
            t0 = time.perf_counter()

        # xfab enumerates allowed planes on the host. Do not combine a
        # sample-frame ray with laboratory-frame detector corners.
        angle = detector._get_wrapping_cone(beam.xray_dir, translation)
        self.phase._setup_diffracting_planes(
            wavelength=beam.wavelength, min_bragg_angle=0.0, max_bragg_angle=float(angle) + 0.1
        )
        miller = ensure_torch(self.phase.miller_indices).reshape(-1, 3)
        if self.phase.structure_factors is not None:
            factors = ensure_torch(self.phase.structure_factors).square().sum(dim=1)
            allowed = factors > 1e-6
            miller, factors = miller[allowed], factors[allowed]
        else:
            factors = miller.new_ones(len(miller))
        hkl_vectors = miller @ ensure_torch(form_b_mat(self.phase.unit_cell)).T
        identity = torch.eye(3, dtype=positions.dtype, device=positions.device)
        transforms = (identity - self.strains[hit]) @ self.orientaions[hit]
        tolerance = threshold * (self.max_misorientation + torch.linalg.vector_norm(exposure))

        # Bound both the grain x hkl search and the much larger per-hit
        # matrix inversions. Retain the user's smaller explicit peak limit.
        available = _workspace_bytes(positions.device)
        batch = min(int(peaks_batch_size), max(1, available // 4096))
        matches = _reflections(
            transforms, hkl_vectors, incident, beam.wavelength, tolerance, max(1, available // 128)
        )
        count = 0
        for grains, planes, vectors in matches:
            for first in range(0, len(grains), batch):
                section = slice(first, first + batch)
                rows, cols = grains[section], planes[section]
                directions, partial, norm, divergence = _get_diffraction_arcsegment(
                    vectors[section], spread[rows], incident, beam.wavelength
                )
                cosine = directions @ normal
                distance = ((origin - positions[rows]) @ normal) / cosine
                # Only forward intersections can reach the detector.
                keep = torch.where(
                    (partial > -threshold) & (distance >= 0) & torch.isfinite(distance)
                )[0]
                if not len(keep):
                    continue
                count += len(keep)
                rows, cols = rows[keep], cols[keep]
                directions, distance = directions[keep], distance[keep]
                projected, thickness = self.splat_grainshapes(directions, shapes[rows], axes, pitch)
                intercept = positions[rows] + distance[:, None] * directions
                centers = (intercept - origin) @ pixel_axes.T

                blur = divergence[keep] * distance[:, None, None].square()
                blur = pixel_axes @ blur @ pixel_axes.T
                precision = torch.linalg.inv(torch.linalg.inv(projected) + blur)
                spread_scale = torch.sqrt(torch.linalg.det(precision) / torch.linalg.det(projected))
                scale = (
                    factors[cols] * thickness * torch.exp(partial[keep]) * norm[keep] * spread_scale
                    * beam_scale[rows] * _polarization(directions, polarization) * cosine[keep].abs()
                )
                image += detector.render_gaussian_splats(
                    centers, scale, precision, threshold + partial[keep]
                )

        if verbose:
            print(f"Projected {count} reflections in {time.perf_counter() - t0:.4g} s.")
        return image

    def splat_grainshapes(
        self,
        mean_scattering_directions: Tensor,
        shape_concentration_tensors: Tensor,
        W: Tensor,
        pixellengths: Tensor,
    ):
        """ Project the labratory space shape-concentration-tensors of a range of grains along a the scattering directions
        into 2D detector pixels space.

        Parameters
        ----------
        mean_scattering_directions : Tensor
            Scattering direction unit vectors, shape ``(N, 3)``
        shape_concentration_tensors : Tensor
            Shape concentration tensors in laboratory coordinates, shape ``(N, 3, 3)``
        W : Tensor
            Pixel-direction unit vectors stacked, shape ``(2, 3)``
        pixellengths : Tensor
            Pixel lengths, shape ``(2, 3)``
            
        Returns
        -------
        projected_shape_pixelunits : Tensor
            Concentarion tensor of the projected grainshape in detector pixel units, shape ``(N, 2, 2)``  
        projected_thicknes_scale_factors : Tensor
            Intensity scaling factor due the projected thickness of the grain, shape ``(N,)``
        """

        # grain_volume = torch.sqrt(1/torch.linalg.det(shape_concentration_tensors))
        dSd = torch.einsum('xi,xij,xj->x', mean_scattering_directions, shape_concentration_tensors, mean_scattering_directions)

        inner_term = shape_concentration_tensors - torch.einsum(
            'xij,xj,xk,xkl->xil',
            shape_concentration_tensors,
            mean_scattering_directions,
            mean_scattering_directions,
            shape_concentration_tensors,
        ) / dSd[:, None, None]
        
        W_scaled = W * pixellengths[:, None]
        projected_shape_pixelunits = torch.einsum(
            'ui,xij,vj->xuv', W_scaled, inner_term, W_scaled, 
        )

        return projected_shape_pixelunits, 1/torch.sqrt(dSd)


    def transform(
            self,
            rigid_body_motion : RigidBodyMotion,
            time : float = 1.0,
        ):
        """Transform the polycrystal by performing a rigid body motion.

        This updates all the sample-information in-place.

        Parameters
        ----------
        rigid_body_motion : RigidBodyMotion
            Rigid body motion object describing the polycrystal transformation
            as a function of time on the domain ``time=[0, 1]``.
        time : float
            Time between ``[0, 1]`` at which to call the rigid body motion.
        """

        # Get rotation matrix and translation vector.
        Rot_mat = rigid_body_motion.rotator.get_rotation_matrix(
            rigid_body_motion.rotation_angle * time
        )
        translation_vector = rigid_body_motion.translation * time

        # Rotate vectors:
        self.positions = torch.einsum('ij,gj->gi', Rot_mat, self.positions-rigid_body_motion.origin[None,:])+rigid_body_motion.origin[None,:]

        # Rotate lattices
        self.orientaions = torch.einsum('ij,gjk->gik', Rot_mat, self.orientaions)

        #Rotate tensors
        self.shape_concentration_tensors = torch.einsum('ij,gjk,lk ->gil', Rot_mat, self.shape_concentration_tensors, Rot_mat)
        self.misori_concentration_tensors = torch.einsum('ij,gjk,lk ->gil', Rot_mat, self.misori_concentration_tensors, Rot_mat)
        self.strains = torch.einsum('ij,gjk,lk ->gil', Rot_mat, self.strains, Rot_mat)
        
        #Translate
        self.positions = self.positions + translation_vector[None, :] 


    # ------------------------------------------------------------------------------------------
    # The methods below here are for computing polefigures, not needed for diffraction patterns.
    # ------------------------------------------------------------------------------------------
    def render_polefigure(
        self,
        hkl: tuple[int],
        resolution_in_degrees: float = 1.0,
        both_hemispheres: bool = False,
        max_misorientation: float = 0.1,
    ):
        
        # Make coordinate arrays
        if both_hemispheres:
            polar, azim = np.meshgrid(np.linspace(0, np.pi, int(180//resolution_in_degrees)+1),
                                      np.linspace(0, 2*np.pi, int(360//resolution_in_degrees)+1))
        else:
            polar, azim = np.meshgrid(np.linspace(0, np.pi/2, int(90//resolution_in_degrees)+1),
                                      np.linspace(0, 2*np.pi, int(360//resolution_in_degrees)+1))
            
        y_map = torch.tensor(np.stack([
            np.sin(polar) * np.cos(azim),
            np.sin(polar) * np.sin(azim),
            np.cos(polar)
            ], axis=-1))
        
        p, scale, T_proj = self.splat_onto_polefigure(hkl)
        patch_size = 16
        
        f = self.rasterize_on_unitvector_map(
            y_map,
            p,
            scale,
            T_proj,
            max_angle= 3*max_misorientation + (resolution_in_degrees*np.pi/180)*patch_size/2,
        )

        return f, polar, azim

    def splat_onto_polefigure(
            self,
            hkl: tuple[int],
        ):

        """Return unit poles, integrated volume weights and tangent-plane precision."""
        indices = ensure_torch(hkl)
        if indices.shape != (3,) or not torch.isfinite(indices).all() or not indices.any():
            raise ValueError("hkl must be a finite, nonzero three-vector")
        h = ensure_torch(form_b_mat(self.phase.unit_cell)) @ indices
        h = h / torch.linalg.vector_norm(h)
        poles = torch.einsum("gij,sjk,k->gsi", self.orientaions, ensure_torch(self.phase.rot), h)

        # S is the inverse shape covariance. Gaussian volume is proportional
        # to det(S)^(-1/2), so doubling all radii must give eight times the mass.
        _, logdet = torch.linalg.slogdet(self.shape_concentration_tensors)
        fraction = torch.softmax(-0.5 * logdet, dim=0) / poles.shape[1]
        precision = self.misori_concentration_tensors
        along_pole = torch.einsum("gsi,gij,gsj->gs", poles, precision, poles)
        projected = _project_misorientation_tensor(
            precision[:, None].expand(-1, poles.shape[1], -1, -1).reshape(-1, 3, 3),
            poles.reshape(-1, 3),
        ).reshape(*poles.shape[:2], 3, 3)
        scale = fraction[:, None] * 2 * torch.sqrt(torch.linalg.det(precision)[:, None] / along_pole)
        return poles, scale, projected

    def rasterize_on_unitvector_map(
        self,
        y : Tensor,
        p : Tensor,
        scale : Tensor,
        T_proj : Tensor,
        max_angle: float,
        patch_size: int = 16,
    ):
        
        shape = y.shape[:2]
        min_dp = np.cos(max_angle)
        n_patches_dim1 = (shape[0]-1)//patch_size+1
        n_patches_dim2 = (shape[1]-1)//patch_size+1

        # Rasterization
        f = y.new_zeros(shape)

        for patch_index_1 in range(n_patches_dim1):
            for patch_index_2 in range(n_patches_dim2):

                # Figure out what splat lie in this pole figure patch
                y_patch = y[patch_size*patch_index_1:patch_size*(patch_index_1+1),
                            patch_size*patch_index_2:patch_size*(patch_index_2+1)]
                patch_mean = torch.mean(y_patch, axis=(0, 1))
                patch_mean_y = patch_mean / torch.linalg.norm(patch_mean)
                include_index = torch.abs(torch.einsum('gsj,j->gs', p, patch_mean_y)) > min_dp
                                # If none, continue
                if not torch.any(include_index):
                    continue

                # Evaluate gaussians
                arg = -torch.einsum('pai,xij,paj->xpa', y_patch, T_proj[include_index], y_patch)
                vals = torch.exp(arg) * scale[include_index][:, None, None]
                
                f[patch_size*patch_index_1:patch_size*(patch_index_1+1),
                  patch_size*patch_index_2:patch_size*(patch_index_2+1)]\
                    += torch.sum(vals, axis=0)

        return f
