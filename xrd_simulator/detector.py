"""The detector module is used to represent a 2D area detector. After diffraction from a
:class:`xrd_simulator.polycrystal.Polycrystal` has been computed, the detector can render
the scattering as a pixelated image via the :func:`xrd_simulator.detector.Detector.render`
function.

Here is a minimal example of how to instantiate a detector object and save it to disc:

    Examples:
        .. literalinclude:: examples/example_init_detector.py

Below follows a detailed description of the detector class attributes and functions.

"""

from typing import Any, Dict, List, Optional, Tuple, Union

import dill
import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor

from xrd_simulator import _airy, utils
from xrd_simulator.utils import ensure_numpy, ensure_torch, return_device_memory

torch.set_default_dtype(torch.float64)


def _workspace_bytes(device):
    """Use at most a quarter of free memory for temporary pixel grids."""
    report = return_device_memory(device)
    if not report["available_gb"]:  # A memory query failed.
        return 32 << 20
    cap = 256 << 20 if device.type == "cuda" else 128 << 20
    return min(cap, int(report["free_gb"] * (1 << 30) / 4))


class Detector:
    """Represents a rectangular 2D area detector.

    The detector collects :class:`xrd_simulator.scattering_unit.ScatteringUnit`
    during diffraction from a :class:`xrd_simulator.polycrystal.Polycrystal`.
    The detector implements various rendering of the scattering as 2D pixelated
    frames. The detector geometry is described by specifying the locations of
    three detector corners. The detector is described in the laboratory
    coordinate system.

    Parameters
    ----------
    det_corner_0 : numpy.ndarray
        Detector corner 3D coordinates, shape ``(3,)``. The origin of the
        detector is at this corner.
    det_corner_1 : numpy.ndarray
        Detector corner 3D coordinates, shape ``(3,)``. Defines the y-axis
        direction of the detector.
    det_corner_2 : numpy.ndarray
        Detector corner 3D coordinates, shape ``(3,)``. Defines the z-axis
        direction of the detector.
    n_pixels : int or tuple, optional
        Number of pixels. Can be a single int (square detector) or tuple
        ``(n_z, n_y)``. If provided, pixel sizes are calculated automatically
        from detector dimensions. Mutually exclusive with ``pixel_size``.
    pixel_size : float or tuple, optional
        Pixel side length in microns. Can be a single value (square pixels)
        or tuple ``(pixel_size_z, pixel_size_y)`` for rectangular pixels.
        ``zdhat`` is the unit vector from ``det_corner_0`` towards
        ``det_corner_2``. ``ydhat`` is the unit vector from ``det_corner_0``
        towards ``det_corner_1``.
    gaussian_sigma : float, optional
        Standard deviation of the Gaussian point spread function in pixels.
        Use 0 for a delta response. Default is 1.0.
    kernel_threshold : float, optional
        Intensity threshold used to determine the kernel size. The kernel will
        extend until the Gaussian tail drops below this value. Default is 0.02.
    max_gaussian_kernel_radius : int
        Maximum radius of the Gaussian kernel. Default is 2 providing a 5x5 kernel, which is consistent with the Airy method.
        When the Gaussian kernel radius is larger than this value, the kernel will be truncated.
    use_lorentz : bool, optional
        Whether to apply the Lorentz factor correction. Default is ``True``.
    use_polarization : bool, optional
        Whether to apply the polarization factor correction. Default is ``True``.
    use_structure_factor : bool, optional
        Whether to apply the structure factor. Default is ``True``.

    Attributes
    ----------
    pixel_size_z : float
        Pixel side length along ``zdhat`` (rectangular pixels) in microns.
    pixel_size_y : float
        Pixel side length along ``ydhat`` (rectangular pixels) in microns.
    det_corner_0 : torch.Tensor
        Detector corner 3D coordinates, shape ``(3,)``. The origin of the
        detector.
    det_corner_1 : torch.Tensor
        Detector corner 3D coordinates, shape ``(3,)``.
    det_corner_2 : torch.Tensor
        Detector corner 3D coordinates, shape ``(3,)``.
    frames : list
        Analytical diffraction frames.
    zdhat : torch.Tensor
        Detector basis vector along the z-axis direction.
    ydhat : torch.Tensor
        Detector basis vector along the y-axis direction.
    normal : torch.Tensor
        Detector normal, formed as the cross product:
        ``torch.cross(self.zdhat, self.ydhat)``.
    zmax : torch.Tensor
        Detector width along ``zdhat``.
    ymax : torch.Tensor
        Detector height along ``ydhat``.
    pixel_coordinates : torch.Tensor
        Real space 3D detector pixel coordinates, shape ``(n_z, n_y, 3)``.
    gaussian_sigma : float
        Standard deviation of the Gaussian point spread function.
    kernel_threshold : float
        Threshold value that determines the kernel size.
    gaussian_kernel : torch.Tensor
        Pre-computed normalized 2D Gaussian kernel.
    lorentz_factor : bool
        Whether the Lorentz factor correction is applied.
    polarization_factor : bool
        Whether the polarization factor correction is applied.
    structure_factor : bool
        Whether the structure factor is applied.
    """

    # ------------------------------------------------------------------
    # 1. Core lifecycle
    # ------------------------------------------------------------------

    def __init__(
        self,
        det_corner_0: npt.NDArray,
        det_corner_1: npt.NDArray,
        det_corner_2: npt.NDArray,
        n_pixels: int | tuple = None,
        pixel_size: float | tuple = None,
        gaussian_sigma: float = 1.0,
        kernel_threshold: float = 0.02,
        max_gaussian_kernel_radius: int = 2,
        use_lorentz: bool = True,
        use_polarization: bool = True,
        use_structure_factor: bool = True,
    ):
        self.det_corner_0 = ensure_torch(det_corner_0)
        self.det_corner_1 = ensure_torch(det_corner_1)
        self.det_corner_2 = ensure_torch(det_corner_2)

        self.zmax = torch.linalg.norm(self.det_corner_2 - self.det_corner_0)
        self.ymax = torch.linalg.norm(self.det_corner_1 - self.det_corner_0)

        # Determine pixel sizes from either n_pixels or pixel_size
        if n_pixels is not None:
            if pixel_size is not None:
                raise ValueError("Cannot specify both n_pixels and pixel_size")
            if isinstance(n_pixels, (tuple, list)):
                n_z, n_y = n_pixels
            else:
                n_z = n_y = n_pixels
            self.pixel_size_z = self.zmax / n_z
            self.pixel_size_y = self.ymax / n_y
        elif pixel_size is not None:
            if isinstance(pixel_size, (tuple, list)):
                self.pixel_size_z = ensure_torch(pixel_size[0])
                self.pixel_size_y = ensure_torch(pixel_size[1])
            else:
                self.pixel_size_z = ensure_torch(pixel_size)
                self.pixel_size_y = ensure_torch(pixel_size)
        else:
            raise ValueError("Must specify either n_pixels=(n_z, n_y) or pixel_size")

        self.zdhat = (self.det_corner_2 - self.det_corner_0) / self.zmax
        self.ydhat = (self.det_corner_1 - self.det_corner_0) / self.ymax
        self.normal = torch.linalg.cross(self.zdhat, self.ydhat)
        self.normal = self.normal / torch.linalg.norm(self.normal)
        self.frames = []
        self.pixel_coordinates = self._get_pixel_coordinates()
        self.gaussian_sigma = float(gaussian_sigma)
        self.kernel_threshold = float(kernel_threshold)
        if not np.isfinite(self.gaussian_sigma) or self.gaussian_sigma < 0:
            raise ValueError("gaussian_sigma must be finite and non-negative")
        if not 0 <= self.kernel_threshold < 1:
            raise ValueError("kernel_threshold must be in [0, 1)")
        self._verbose = False
        self._max_gaussian_kernel_radius = max_gaussian_kernel_radius
        self.gaussian_kernel = self._generate_gaussian_kernel()

        self.lorentz_factor = use_lorentz
        self.polarization_factor = use_polarization
        self.structure_factor = use_structure_factor
        self.shape = self.pixel_coordinates.shape[:2]


    def save(self, path: str) -> None:
        """Save detector to disk.

        Parameters
        ----------
        path : str
            Output file path. The ``.det`` extension is added if missing.
        """
        if not path.endswith(".det"):
            path = path + ".det"
        with open(path, "wb") as f:
            dill.dump(self, f, dill.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str) -> "Detector":
        """Load detector from disk.

        Parameters
        ----------
        path : str
            Path to ``.det`` file.

        Returns
        -------
        Detector
            Loaded Detector instance.

        Raises
        ------
        ValueError
            If file extension is not ``.det``.
        """
        if not path.endswith(".det"):
            raise ValueError("The loaded motion file must end with .det")
        with open(path, "rb") as f:
            loaded = dill.load(f)
            loaded.normal = ensure_torch(loaded.normal)
            loaded.det_corner_0 = ensure_torch(loaded.det_corner_0)
            loaded.det_corner_1 = ensure_torch(loaded.det_corner_1)
            loaded.det_corner_2 = ensure_torch(loaded.det_corner_2)
            loaded.zdhat = ensure_torch(loaded.zdhat)
            loaded.ydhat = ensure_torch(loaded.ydhat)
            loaded.zmax = ensure_torch(loaded.zmax)
            loaded.ymax = ensure_torch(loaded.ymax)
            loaded.pixel_size_z = ensure_torch(loaded.pixel_size_z)
            loaded.pixel_size_y = ensure_torch(loaded.pixel_size_y)
            loaded.gaussian_kernel = ensure_torch(loaded.gaussian_kernel)
            loaded.pixel_coordinates = ensure_torch(loaded.pixel_coordinates)
            return loaded

    # ------------------------------------------------------------------
    # 2. High-level public API
    # ------------------------------------------------------------------

    def render(
        self,
        peaks_dict: Dict[str, Union[torch.Tensor, List[str]]],
        frames_to_render: int = 1,
        method: str = "auto",
        macro_grain_limit=None,  # depends on the detector pixel size
        micro_grain_limit=0.1**3,  # in cubic microns
        render_dtype: torch.dtype | None = None,
        verbose: bool | None = None,
    ) -> tuple[torch.Tensor, Dict[str, Union[torch.Tensor, List[str]]]]:
        """Render diffraction frames using different peak profile methods.

        Three physically motivated rendering methods are provided, each
        targeting a different grain-size regime.  See the individual
        rendering methods for detailed physical justification.

        - ``'nano'``:  Airy-disk profiles for sub-micron crystallites
          where the finite-lattice assumption breaks down and the
          Fourier transform of the lattice is no longer a delta.
          See :meth:`_render_airy_peaks`.
        - ``'micro'``: Gaussian point-spread for medium grains (~0.1–10 µm)
          where the instrument response dominates the spot shape.
          See :meth:`_render_gauss_peaks`.
        - ``'macro'``: Volume projection for grains larger than the pixel
          size, capturing crystal morphology and strain.
          See :meth:`_render_projected_volumes`.
        - ``'auto'``:  Automatically selects per-peak based on grain volume
          (``macro_grain_limit`` / ``micro_grain_limit`` thresholds).

        Parameters
        ----------
        peaks_dict : dict
            Peak data dictionary containing ``'peaks'`` tensor and metadata
            columns.
        frames_to_render : int, optional
            Number of frames to generate. The diffraction time domain ``[0, 1]``
            is divided into ``frames_to_render`` equal bins, and each peak is
            assigned to the frame corresponding to its diffraction time. When
            set to 1, all peaks are rendered into a single integrated frame.
            Values less than 1 are clamped to 1. Default is 1.
        method : str, optional
            Rendering method: ``'micro'``, ``'nano'``, ``'macro'``, or ``'auto'``.
            Default is ``'auto'``.
        macro_grain_limit : float, optional
            Grains at or above this volume (cubic microns) use macro rendering,
            including when thresholds overlap. Default is ``min(pixel_size)**3``.
        micro_grain_limit : float, optional
            Volume threshold (cubic microns) below which grains use the nano
            rendering method. Default is ``0.001`` (0.1³ cubic microns).
        render_dtype : torch.dtype, optional
            Data type for rendered frames. If ``None``, uses the dtype of the
            peaks tensor.
        verbose : bool or None, optional
            If ``True``, print progress messages during rendering. If ``None``,
            inherits the ``verbose`` flag from ``peaks_dict`` (set by
            ``polycrystal.diffract``). Defaults to ``True`` if neither is set.

        Returns
        -------
        diffraction_frames : torch.Tensor
            Rendered diffraction frames with shape ``(frames, height, width)``.
        peaks_dict : dict
            Updated peak data dictionary with detector intersection columns
            (``zd``, ``yd``, ``incident_angle``, ``frame``,
            ``intensity_factors``) appended and non-visible / invalid peaks
            filtered out.  Identical to the output of
            :meth:`peaks_detector_intersection`.

        Raises
        ------
        ValueError
            If an invalid method is specified.
        """

        target_dtype = (
            render_dtype if render_dtype is not None else peaks_dict["peaks"].dtype
        )
        if verbose is None:
            verbose = peaks_dict.get("verbose", True)
        self._verbose = verbose  # Store for use in rendering methods

        if frames_to_render < 1:
            frames_to_render = 1
            if self._verbose:
                print("[Detector.render] frames_to_render < 1, setting to 1")

        peaks_dict = self.peaks_detector_intersection(
            peaks_dict, frames_to_render, verbose
        )
        peaks = peaks_dict["peaks"]
        beam = peaks_dict.get("beam", None)
        lab_mesh = peaks_dict.get("mesh_lab", None)
        rigid_body_motion = peaks_dict.get("rigid_body_motion", None)

        if method == "macro":
            diffraction_frames = self._render_projected_volumes(
                peaks, beam, lab_mesh, rigid_body_motion, frames_to_render, target_dtype
            )
        elif method == "micro":
            diffraction_frames = self._render_gauss_peaks(
                peaks, frames_to_render, target_dtype
            )
        elif method == "nano":
            diffraction_frames = self._render_airy_peaks(
                peaks, frames_to_render, target_dtype
            )
        elif method == "auto":
            if macro_grain_limit is None:
                macro_grain_limit = torch.minimum(self.pixel_size_y, self.pixel_size_z) ** 3
            large = peaks[:, 21] >= macro_grain_limit
            small = (peaks[:, 21] < micro_grain_limit) & ~large
            medium = ~(large | small)

            # Keep the addition order and reuse the first nonempty frame stack.
            diffraction_frames = None
            for mask, render, extra in (
                (small, self._render_airy_peaks, ()),
                (large, self._render_projected_volumes, (beam, lab_mesh, rigid_body_motion)),
                (medium, self._render_gauss_peaks, ()),
            ):
                group = peaks[mask]
                if not group.shape[0]:
                    continue
                contribution = render(group, *extra, frames_to_render, target_dtype)
                if diffraction_frames is None:
                    diffraction_frames = contribution
                else:
                    diffraction_frames.add_(contribution)
                del contribution
            if diffraction_frames is None:
                diffraction_frames = peaks.new_zeros(
                    (frames_to_render, *self.shape), dtype=target_dtype
                )
        else:
            raise ValueError(
                f"Invalid method: {method}. Must be one of: 'micro', 'nano', 'macro', or 'auto'"
            )

        return diffraction_frames, peaks_dict

    def contains(self, zd: torch.Tensor, yd: torch.Tensor) -> torch.Tensor:
        """Check if detector coordinates are within bounds.

        Parameters
        ----------
        zd : torch.Tensor
            Z-axis detector coordinates.
        yd : torch.Tensor
            Y-axis detector coordinates.

        Returns
        -------
        torch.Tensor
            Boolean tensor indicating which coordinates are within detector
            bounds.
        """
        return (zd >= 0) & (zd <= self.zmax) & (yd >= 0) & (yd <= self.ymax)

    def render_gaussian_splats(
            self,
            uv_corrds: Tensor,
            scale_factors: Tensor,
            concentration_tensors: Tensor,
            threshold: Tensor,
            patch_size: int =32,
        ):
        r"""Basic 2D Gaussian rasterizer. Each gaussian has the expression:

        .. math:: f = s \exp(-[u-u_0, v-v_0] S [u-u_0, v-v_0]^T).
        
        Parameters
        ----------
        uv_corrds : Tensor
            Centroid pixel coordinates, shape ``(N, 2)``
        scale_factors : Tensor
            Intensity scale factors, shape ``(N,)``
        concentration_tensors : Tensor
            Shape concentration tensors, shape ``(N, 2, 2)``
        threshold : Tensor, shape ``(N,)``
            Per gaussian threshold value used to truncate the Gaussians. Gaussians are set to zero
            when the value falls bellow ``scale_factors*torch.exp(-theshold)``.
        patch_size : int
            For evaluation the detector is split into patches of shize `patch_size` by `patch_size`.

        Returns
        -------
        detector_image : Tensor
            Detector image, shape ``self.shape``.
        """

        # assert np.allclose(concentration_tensors[:, 0, 1], concentration_tensors[:, 1, 0])

        u, v = torch.meshgrid(torch.arange(self.shape[0]), torch.arange(self.shape[1]))
        f = torch.zeros(self.shape)
        n_patches_dim1 = (self.shape[0]-1)//patch_size+1
        n_patches_dim2 = (self.shape[1]-1)//patch_size+1

        ### SnugBox algorithm from https://speedysplat.github.io/
        D = concentration_tensors[:, 0, 1]**2 - concentration_tensors[:, 0, 0]*concentration_tensors[:, 1, 1]
        x_dargs = torch.sqrt(- threshold * concentration_tensors[:, 0, 1]**2/ D / concentration_tensors[:, 0, 0])
        sqrt_term = torch.sqrt(D  * x_dargs**2 + threshold * concentration_tensors[:, 1, 1])
        y_offset = torch.abs((np.abs(concentration_tensors[:, 0, 1]) * x_dargs + sqrt_term)/concentration_tensors[:, 1, 1])

        y_dargs = torch.sqrt(- threshold * concentration_tensors[:, 0, 1]**2/ D / concentration_tensors[:, 1, 1])
        sqrt_term = torch.sqrt(D  * y_dargs**2 + threshold * concentration_tensors[:, 0, 0])
        x_offset = torch.abs((np.abs(concentration_tensors[:, 0, 1])* y_dargs + sqrt_term)/concentration_tensors[:, 0, 0])

        # Loop over patches (Should be parallelized)
        for patch_index_1 in range(n_patches_dim1):    
            for patch_index_2 in range(n_patches_dim2):

                patch_slice = (slice(patch_size*patch_index_1, patch_size*(patch_index_1+1)),
                               slice(patch_size*patch_index_2, patch_size*(patch_index_2+1)),)
                patch_center = torch.Tensor([(patch_index_1+0.5)*patch_size, (patch_index_2+0.5)*patch_size]) 

                # Determine which gaussians bounding boxes intersect this patch
                in_bbox_x = torch.logical_and(patch_center[0] - 0.5 * patch_size < x_offset + uv_corrds[:,0],
                                              patch_center[0] + 0.5 * patch_size > -x_offset + uv_corrds[:,0])
                in_bbox_y = torch.logical_and(patch_center[1] - 0.5 * patch_size < y_offset + uv_corrds[:,1],
                                              patch_center[1] + 0.5 * patch_size > -y_offset + uv_corrds[:,1])
                include_index = torch.logical_and(in_bbox_x, in_bbox_y)

                # Evaluate the gaussians
                local_coords = torch.stack([u[patch_slice][None, :, :] - uv_corrds[include_index, 0, None, None],
                                            v[patch_slice][None, :, :] - uv_corrds[include_index, 1, None, None],
                                            ], axis=1)
                arg = torch.einsum('xiuv,xij,xjuv->xuv' ,local_coords, concentration_tensors[include_index, :, :], local_coords)
                below_threshold = arg < threshold[include_index, None, None]
                f[patch_slice] += torch.sum(scale_factors[include_index, None, None] * torch.exp(-arg)*below_threshold, axis=0)
        return f

    # ------------------------------------------------------------------
    # 3. Geometry & coordinate helpers
    # ------------------------------------------------------------------

    def _get_pixel_coordinates(self) -> torch.Tensor:
        """Calculate real-space coordinates for each detector pixel.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(Z, Y, 3)`` containing 3D coordinates for each
            pixel center.
        """
        # Get device from det_corner_0 to ensure all tensors are on same device
        dev = self.det_corner_0.device

        zds = torch.arange(0, self.zmax, self.pixel_size_z, device=dev)
        yds = torch.arange(0, self.ymax, self.pixel_size_y, device=dev)
        Z, Y = torch.meshgrid(zds, yds, indexing="ij")
        Zds = torch.zeros((len(zds), len(yds), 3), device=dev)
        Yds = torch.zeros((len(zds), len(yds), 3), device=dev)
        for i in range(3):
            Zds[:, :, i] = Z
            Yds[:, :, i] = Y
        pixel_coordinates = (
            self.det_corner_0.reshape(1, 1, 3)
            + Zds * self.zdhat.reshape(1, 1, 3)
            + Yds * self.ydhat.reshape(1, 1, 3)
        )
        return pixel_coordinates

    def _get_intersection(
        self, ray_direction: torch.Tensor, source_point: torch.Tensor
    ) -> torch.Tensor:
        """Get detector intersection coordinates for rays.

        Parameters
        ----------
        ray_direction : torch.Tensor
            Direction vectors for each ray, shape ``(N, 3)`` or ``(3,)``.
        source_point : torch.Tensor
            Origin points for each ray, shape ``(N, 3)`` or ``(3,)``.

        Returns
        -------
        torch.Tensor
            Intersection coordinates ``(zd, yd)`` and incident angles, shape
            ``(N, 3)``.
        """
        # Use the detector's geometry precision even for float32 peak tables.
        ray_direction = ray_direction.to(dtype=self.normal.dtype)
        source_point = source_point.to(dtype=self.normal.dtype)
        if ray_direction.dim() == 1:
            ray_direction = ray_direction.unsqueeze(0)
        if source_point.dim() == 1:
            source_point = source_point.unsqueeze(0)

        s = torch.matmul(self.det_corner_0 - source_point, self.normal) / torch.matmul(
            ray_direction, self.normal
        )

        intersection = source_point + ray_direction * s.unsqueeze(1)
        intersection[s < 0] = np.nan
        zd = torch.matmul(intersection - self.det_corner_0, self.zdhat)
        yd = torch.matmul(intersection - self.det_corner_0, self.ydhat)

        ray_dir_norm = ray_direction / torch.norm(ray_direction, dim=1).unsqueeze(-1)
        normal_norm = self.normal / torch.linalg.norm(self.normal)
        cosine_theta = torch.matmul(ray_dir_norm, -normal_norm)
        incident_angle_deg = torch.arccos(cosine_theta.clamp(-1, 1)) * (180 / torch.pi)
        return torch.stack((zd, yd, incident_angle_deg), dim=1)

    def _get_wrapping_cone(
        self, k: torch.Tensor, source_point: torch.Tensor
    ) -> torch.Tensor:
        """Compute cone that wraps detector corners around wavevector.

        Parameters
        ----------
        k : torch.Tensor
            Central wavevector of cone, shape ``(3,)``.
        source_point : torch.Tensor
            Cone vertex point, shape ``(3,)``.

        Returns
        -------
        torch.Tensor
            Half-angle of cone opening in radians.
        """
        # Ensure k and source_point are torch tensors
        k = ensure_torch(k)
        source_point = ensure_torch(source_point)

        fourth_corner_of_detector = self.det_corner_2 + (
            self.det_corner_1 - self.det_corner_0[:]
        )
        geom_mat = torch.zeros((3, 4))
        for i, det_corner in enumerate(
            [
                self.det_corner_0,
                self.det_corner_1,
                self.det_corner_2,
                fourth_corner_of_detector,
            ]
        ):
            geom_mat[:, i] = det_corner - source_point
        normalised_local_coord_geom_mat = geom_mat / torch.linalg.norm(geom_mat, axis=0)
        cone_opening = torch.arccos(
            torch.matmul(normalised_local_coord_geom_mat.T, k / torch.linalg.norm(k))
        )
        return torch.max(cone_opening) / 2.0

    def _detector_coordinate_to_pixel_index(
        self, zd: float, yd: float
    ) -> Tuple[int, int]:
        """Convert detector coordinates to pixel indices.

        Parameters
        ----------
        zd : float
            Z-axis detector coordinate in microns.
        yd : float
            Y-axis detector coordinate in microns.

        Returns
        -------
        tuple of int
            ``(row_index, col_index)`` pixel indices.
        """
        row_index = int(zd / self.pixel_size_z)
        col_index = int(yd / self.pixel_size_y)
        return row_index, col_index

    def _get_projected_bounding_box(
        self, proj_context: Dict[str, Any]
    ) -> Optional[Tuple[int, int, int, int]]:
        """Compute bounding detector pixel indices for a convex hull projection.

        Parameters
        ----------
        proj_context : dict
            Dictionary containing:

            - ``'convex_hull'``: ConvexHull object to project.
            - ``'scattered_wave_vector'``: Direction of scattered wave.

        Returns
        -------
        tuple of int or None
            ``(min_row, max_row, min_col, max_col)`` indices for slicing the
            detector frame array. Returns ``None`` if the projection does not
            intersect the detector.
        """
        # Get vertices from convex hull (numpy) and convert to torch
        hull = proj_context["convex_hull"]
        vertices = ensure_torch(hull.points[hull.vertices])

        # Reshape scattered_wave_vector to (N,3) by repeating for each vertex
        scattered_vec = proj_context["scattered_wave_vector"]
        scattered_vec = scattered_vec.unsqueeze(0).repeat(vertices.shape[0], 1)

        # Get intersections - stays in torch
        projected_vertices = self._get_intersection(scattered_vec, vertices)

        # Calculate bounds using torch operations
        zmax = self.zmax
        ymax = self.ymax

        # Get z and y columns, filter out NaN values for min/max
        z_vals = projected_vertices[:, 0]
        y_vals = projected_vertices[:, 1]
        z_valid = z_vals[~torch.isnan(z_vals)]
        y_valid = y_vals[~torch.isnan(y_vals)]

        if z_valid.numel() == 0 or y_valid.numel() == 0:
            return None

        min_zd = max(float(z_valid.min().item()), 0)
        max_zd = min(float(z_valid.max().item()), float(zmax))
        min_yd = max(float(y_valid.min().item()), 0)
        max_yd = min(float(y_valid.max().item()), float(ymax))

        if min_zd > max_zd or min_yd > max_yd:
            return None

        min_row_indx, min_col_indx = self._detector_coordinate_to_pixel_index(
            min_zd, min_yd
        )
        max_row_indx, max_col_indx = self._detector_coordinate_to_pixel_index(
            max_zd, max_yd
        )

        max_row_indx = min(max_row_indx + 1, int(zmax / self.pixel_size_z))
        max_col_indx = min(max_col_indx + 1, int(ymax / self.pixel_size_y))

        return min_row_indx, max_row_indx, min_col_indx, max_col_indx

    # ------------------------------------------------------------------
    # 4. Peak / frame preprocessing
    # ------------------------------------------------------------------

    def peaks_detector_intersection(
        self,
        peaks_dict: Dict[str, Union[torch.Tensor, List[str]]],
        frames_to_render: int = 1,
        verbose: bool = True,
    ) -> Dict[str, Union[torch.Tensor, List[str]]]:
        """Project diffraction peaks onto the detector and filter to those that hit it.

        Takes the ``peaks_dict`` produced by :meth:`Polycrystal.diffract` and
        determines where each diffracted ray intersects the detector plane.
        Peaks that fall outside the detector area or that have physically
        invalid intensity (e.g. infinite Lorentz factor) are discarded.

        The method performs three steps in order:

        1. **Intersection** — computes where each diffracted ray
           (defined by ``K_out`` and ``Source`` columns) hits the detector
           plane, appending ``zd``, ``yd`` and ``incident_angle``.
        2. **Filtering** — discards peaks that miss the detector
           (via :meth:`contains`) or have non-finite / non-positive
           intensity factors.
        3. **Frame assignment & intensity** — bins peaks into
           *frames_to_render* equal time bins and computes the combined
           ``intensity_factors`` column from the enabled correction
           factors (structure, polarization, Lorentz).

        The following columns are **appended** to the peaks tensor:

        +-----+----------------------+-------------------------------------------------------------+
        | Col | Name                 | Description                                                 |
        +=====+======================+=============================================================+
        | 25  | ``zd``               | Detector z-coordinate of the hit (µm).                      |
        +-----+----------------------+-------------------------------------------------------------+
        | 26  | ``yd``               | Detector y-coordinate of the hit (µm).                      |
        +-----+----------------------+-------------------------------------------------------------+
        | 27  | ``incident_angle``   | Angle between the diffracted ray and the detector normal    |
        |     |                      | (degrees).                                                  |
        +-----+----------------------+-------------------------------------------------------------+
        | 28  | ``frame``            | Frame index assigned from the diffraction time via          |
        |     |                      | equal-width binning over [0, 1].                            |
        +-----+----------------------+-------------------------------------------------------------+
        | 29  | ``intensity_factors``| Product of the enabled correction factors (structure,       |
        |     |                      | polarization, Lorentz) giving the scattering strength per   |
        |     |                      | unit volume.                                                |
        +-----+----------------------+-------------------------------------------------------------+

        Parameters
        ----------
        peaks_dict : dict
            Peak data dictionary as returned by
            :meth:`Polycrystal.diffract`.  Must contain at least
            ``'peaks'`` (torch.Tensor) and ``'columns'`` (list of str).
        frames_to_render : int, optional
            Number of time frames.  The diffraction-time interval [0, 1] is
            split into *frames_to_render* equal bins and each peak is assigned
            to the bin its ``diffraction_time`` falls into.  Default is ``1``.
        verbose : bool, optional
            If ``True``, emit warnings when peaks with invalid intensity
            factors are discarded.  Default is ``True``.

        Returns
        -------
        dict
            A **new** dictionary with the same keys as *peaks_dict* but with
            ``'peaks'`` and ``'columns'`` updated (augmented columns, filtered
            rows).  The original *peaks_dict* is not modified.

        Examples
        --------
        >>> peaks_dict = polycrystal.diffract(beam, motion)
        >>> result = detector.peaks_detector_intersection(peaks_dict,
        ...                                              frames_to_render=5)
        >>> result["columns"][-5:]
        ['zd', 'yd', 'incident_angle', 'frame', 'intensity_factors']
        """
        self._verbose = verbose
        peaks = peaks_dict["peaks"]
        columns = list(peaks_dict["columns"])  # copy to avoid mutating the original

        zd_yd_angle = self._get_intersection(peaks[:, 13:16], peaks[:, 16:19])
        peaks = torch.cat((peaks, zd_yd_angle), dim=1)
        columns.extend(["zd", "yd", "incident_angle"])

        # Filter peaks by detector bounds
        mask = self.contains(
            peaks[:, 25], peaks[:, 26]
        )  # Shifted by 1 due to large_grain column
        peaks = peaks[mask]
        time = peaks[:, 6].contiguous()

        # Handle frame assignment: when frames_to_render==1, assign all to frame 0
        if frames_to_render <= 1:
            frame = torch.zeros(
                (peaks.shape[0], 1), dtype=torch.int64, device=peaks.device
            )
        else:
            bins = torch.linspace(
                0, 1, steps=frames_to_render + 1, dtype=time.dtype, device=time.device
            )
            frame = torch.bucketize(time, bins).unsqueeze(1) - 1
            # Clamp frame indices to valid range [0, frames_to_render-1]
            frame = torch.clamp(frame, 0, frames_to_render - 1)

        peaks = torch.cat((peaks, frame), dim=1)
        columns.append("frame")

        # Compute intensity factors (scattering strength per unit volume)
        # This is the product of structure, polarization, and Lorentz factors
        intensity_factors = peaks.new_ones(peaks.shape[0])
        if self.structure_factor:
            intensity_factors = intensity_factors * peaks[:, 5]
        if self.polarization_factor:
            intensity_factors = intensity_factors * peaks[:, 20]
        if self.lorentz_factor:
            intensity_factors = intensity_factors * peaks[:, 19]

        intensity_factors = intensity_factors.unsqueeze(1)
        peaks = torch.cat((peaks, intensity_factors), dim=1)
        columns.append("intensity_factors")

        # Filter out peaks with infinite or invalid intensity factors (geometrically impossible reflections)
        # These occur when Lorentz factor is infinite (eta near 0° or 180°, or theta near 0°)
        valid_intensity_mask = torch.isfinite(peaks[:, 29]) & (peaks[:, 29] > 0)
        if self._verbose and (n_invalid := (~valid_intensity_mask).sum().item()) > 0:
            import warnings

            # Count specific reasons for invalid peaks
            infinite_mask = torch.isinf(peaks[:, 29])
            n_infinite = infinite_mask.sum().item()
            n_negative_or_zero = ((peaks[:, 29] <= 0) & ~infinite_mask).sum().item()
            n_nan = torch.isnan(peaks[:, 29]).sum().item()

            reason_parts = []
            if n_infinite > 0:
                reason_parts.append(
                    f"{n_infinite} with infinite Lorentz factor (eta ≈ 0°/180° or θ ≈ 0°)"
                )
            if n_negative_or_zero > 0:
                reason_parts.append(f"{n_negative_or_zero} with non-positive intensity")
            if n_nan > 0:
                reason_parts.append(f"{n_nan} with NaN intensity")

            reason_str = "; ".join(reason_parts)
            warnings.warn(
                f"Skipping {n_invalid} peaks with invalid intensity factors: {reason_str}. "
                f"These represent geometrically impossible reflections.",
                UserWarning,
                stacklevel=3,  # Points to render() caller
            )

        peaks = peaks[valid_intensity_mask]

        out = dict(peaks_dict)
        out["peaks"] = peaks
        out["columns"] = columns
        return out

    # ------------------------------------------------------------------
    # 5. Rendering internals – grouped by method
    #    (order matches the 'method' options in render())
    # ------------------------------------------------------------------
    # 5.a Gaussian peaks
    def _render_gauss_peaks(
        self, peaks, frames_to_render, render_dtype: torch.dtype
    ) -> torch.Tensor:
        r"""Render Gaussian peaks — the ``'micro'`` method.

        **Physical motivation (medium grains, ~0.1–10 µm)**

        Grains in this size range are large enough that Scherrer broadening
        is negligible compared with the detector pixel size: the diffracted
        beam is effectively a geometric ray that strikes a single detector
        point.  The observed spot shape is therefore dominated by the
        instrument response — detector point-spread function (PSF), beam
        divergence, and mosaic spread — all of which are well approximated
        by a Gaussian.  Because the intrinsic peak width carries no
        crystallite-size information at this scale, a fast Gaussian
        deposition is both physically appropriate and computationally
        efficient.

        **Implementation**

        Each peak is deposited with sub-pixel accuracy using a combined
        Gaussian kernel whose width folds the interpolation σ and the
        detector PSF σ into a single convolution step:

        .. math::

            G(\sigma_1) \otimes G(\sigma_2)
            = G\!\left(\sqrt{\sigma_1^2 + \sigma_2^2}\right)

        With ``σ_interp = 0.7`` and ``σ_PSF ≈ 1.0``, this gives
        ``σ_combined ≈ 1.21``, eliminating the separate convolution pass.

        Parameters
        ----------
        peaks : torch.Tensor
            Peak data tensor containing positions and intensities.
        frames_to_render : int
            Number of frames to generate.
        render_dtype : torch.dtype
            Data type for rendered frames.

        Returns
        -------
        torch.Tensor
            Rendered diffraction frames with Gaussian peaks, shape
            ``(frames, height, width)``.

        Notes
        -----
        Peak tensor column mapping (after ``peaks_detector_intersection``):

        - 0-24: Original columns from polycrystal (grain_index through peak_index)
        - 25: zd (distance along the detector z-axis in microns)
        - 26: yd (distance along the detector y-axis in microns)
        - 27: incident_angle (in degrees)
        - 28: frame (frame index for time-resolved rendering)
        - 29: intensity_factors (scattering strength per unit volume)
        """

        # Early exit for empty peak list
        if peaks.shape[0] == 0:
            return torch.zeros(
                (
                    frames_to_render,
                    self.pixel_coordinates.shape[0],
                    self.pixel_coordinates.shape[1],
                ),
                device=self.det_corner_0.device,
                dtype=render_dtype,
            )

        diffraction_frames = torch.zeros(
            (
                frames_to_render,
                self.pixel_coordinates.shape[0],
                self.pixel_coordinates.shape[1],
            ),
            device=peaks.device,
            dtype=render_dtype,
        )

        # Get continuous pixel coordinates
        pos_z = peaks[:, 25] / self.pixel_size_z  # zd coordinate
        pos_y = peaks[:, 26] / self.pixel_size_y  # yd coordinate

        # Get integer coordinates for Gaussian interpolation
        z_center = pos_z.round().long()
        y_center = pos_y.round().long()

        # Compute total intensity = intensity_factors × volume
        intensity_factors = peaks[:, 29]  # Scattering strength per unit volume
        volumes = peaks[:, 21]  # Element volumes
        intensities = intensity_factors * volumes  # Total peak intensity

        # Gaussian interpolation parameters (OPTIMIZED for performance)
        # Combines interpolation σ_interp + detector PSF σ_detector into single step
        # Mathematical basis: G(σ₁) ⊗ G(σ₂) = G(√(σ₁² + σ₂²))
        # Using σ_interp=0.7 for sub-pixel interpolation
        sigma_interp = 0.7
        sigma = float((sigma_interp**2 + self.gaussian_sigma**2) ** 0.5)
        radius = max(3, int(3 * sigma) + 1)  # ≈3σ coverage for >99% energy

        offsets = torch.arange(
            -radius, radius + 1, dtype=torch.int32, device=pos_z.device
        )
        dz_grid, dy_grid = torch.meshgrid(offsets, offsets, indexing="ij")
        dz_flat, dy_flat = dz_grid.flatten(), dy_grid.flatten()

        # Two pixel grids, distances, weights, mask and int64 scatter indices.
        bytes_per_peak = dz_flat.numel() * 96
        batch_size = max(1, _workspace_bytes(peaks.device) // bytes_per_peak)

        n_peaks = pos_z.shape[0]
        n_batches = (n_peaks + batch_size - 1) // batch_size
        for batch_idx, start in enumerate(range(0, n_peaks, batch_size)):
            end = min(start + batch_size, n_peaks)
            if self._verbose:
                progress_fraction = end / n_peaks
                utils._print_progress(
                    progress_fraction, f"[Micro] Batch {batch_idx + 1}/{n_batches}"
                )

            z_centers_exp = z_center[start:end].to(torch.int32).unsqueeze(1)
            pos_z_exp = pos_z[start:end].float().unsqueeze(1)
            z_pixels = z_centers_exp + dz_flat.unsqueeze(0)
            z_dist = z_pixels.float() - pos_z_exp
            del z_centers_exp, pos_z_exp

            y_centers_exp = y_center[start:end].to(torch.int32).unsqueeze(1)
            pos_y_exp = pos_y[start:end].float().unsqueeze(1)
            y_pixels = y_centers_exp + dy_flat.unsqueeze(0)
            y_dist = y_pixels.float() - pos_y_exp
            del y_centers_exp, pos_y_exp

            dist_sq = z_dist**2 + y_dist**2

            weights = torch.exp(-dist_sq / (2 * sigma**2))
            weight_sums = weights.sum(dim=1, keepdim=True)
            weights = weights / (weight_sums + 1e-12)
            weights = weights * intensities[start:end].unsqueeze(1)

            valid = (
                (z_pixels >= 0)
                & (z_pixels < diffraction_frames.shape[1])
                & (y_pixels >= 0)
                & (y_pixels < diffraction_frames.shape[2])
                & (weights > 1e-6)
            )  # Only significant weights

            # Locate significant pixels once instead of scanning the mask for
            # each coordinate and again for the weights.
            row, offset = valid.nonzero(as_tuple=True)
            diffraction_frames.index_put_(
                (
                    peaks[start:end][row, 28].long(),
                    z_pixels[row, offset].long(),
                    y_pixels[row, offset].long(),
                ),
                weights[row, offset].to(render_dtype),
                accumulate=True,
            )

        return diffraction_frames

    # 5.b Airy peaks
    def _airy_geometry(self, fwhm_rad, incident_angles):
        # Retain the detector's existing corner-distance and z-pitch scale.
        # Reversing the detector normal changes the angle, not a width's sign.
        distance = torch.linalg.norm(self.det_corner_0)
        cosine = torch.cos(torch.deg2rad(incident_angles)).abs()
        widths = fwhm_rad * (distance / cosine) / self.pixel_size_z * 1.1861
        # One bulk transfer for SciPy, never a device synchronization per peak.
        widths = widths.detach().cpu().numpy()
        radii = _airy.radii_for(
            widths,
            self.gaussian_sigma,
            self.kernel_threshold,
            self.gaussian_kernel.size(0) // 2,
        )
        return widths, radii

    def _estimate_airy_kernel_memory(self, fwhm_rad, incident_angles):
        """Bytes for each unpadded peak, excluding the batch safety factor."""
        _, radii = self._airy_geometry(fwhm_rad, incident_angles)
        sizes = _airy.workspace_per_peak(radii)
        return torch.as_tensor(sizes, device=fwhm_rad.device)

    def _render_airy_peaks(
        self,
        peaks,
        frames_to_render,
        render_dtype: torch.dtype,
        memory_safety_factor: float = 3.0,
    ) -> torch.Tensor:
        """Render Airy-disk peaks — the ``'nano'`` method.

        **Physical motivation (sub-micron / nanometre crystallites)**

        Kinematic diffraction theory assumes an infinite crystal
        lattice, so the Fourier transform of the electron density is a
        set of delta functions at reciprocal-lattice points.  For a
        real crystallite of finite size *D* this assumption breaks
        down: the structure factor is the convolution of and infinite-
        lattice deltas with the Fourier transform of the crystal's
        *shape function* (its finite spatial extent).  The result is no
        longer a delta but a broadened peak — a sinc-like function for
        a 1D stack of *N* planes, or in general the *shape transform*
        of the crystallite (Warren, 1969; Guinier, 1963).

        On a 2D detector, we approximate each peak's shape-broadened
        profile as an Airy disk, ``[2 J_1(x)/x]^2`` — the Fraunhofer
        diffraction pattern of a circular aperture — whose angular
        width scales inversely with *D*.  This is the standard
        approximation for the detector-plane projection of a compact
        crystallite's shape transform, and its FWHM is linked to the
        Scherrer equation (Scherrer, 1918; Patterson, 1939):

        .. math::

            \\text{FWHM}_{2\\theta}
            = \\frac{K\\,\\lambda}{D\\,\\cos\\theta}

        For nanometre-scale grains (volume < ``micro_grain_limit``,
        default 0.1³ µm³) this size broadening dominates the peak
        profile, so the simulator renders each reflection as a 2D Airy
        function whose first-zero radius is derived from the Scherrer
        FWHM.  As the crystallite grows, the Airy disk contracts toward
        a delta function and the method smoothly recovers the point-like
        peaks expected from an effectively infinite lattice.

        A detector point-spread-function (Gaussian convolution) is
        applied after kernel deposition.

        **References**

        - Scherrer, P. (1918). *Göttinger Nachrichten*, **2**, 98.
        - Patterson, A.L. (1939). *Phys. Rev.*, **56**, 978–982.
        - Warren, B.E. (1969). *X-ray Diffraction*. Addison-Wesley,
          Ch. 13.
        - Guinier, A. (1963). *X-ray Diffraction*. W.H. Freeman,
          Ch. 5.

        **Implementation**

        Peaks are processed in memory-aware batches (sorted largest-
        kernel-first) so that broad patterns from the smallest
        crystallites do not exceed available RAM / VRAM.

        Parameters
        ----------
        peaks : torch.Tensor
            Processed peaks tensor with detector intersections and intensity
            factors.
        frames_to_render : int
            Number of frames to generate.
        render_dtype : torch.dtype
            Data type for rendered frames.
        memory_safety_factor : float, optional
            Multiplier for memory estimation to ensure safe batching.
            Default is 3.0.

        Returns
        -------
        torch.Tensor
            Rendered diffraction frames with broadened peaks, shape
            ``(frames, height, width)``.
        """
        frames = peaks.new_zeros((frames_to_render, *self.shape), dtype=render_dtype)
        if not len(peaks):
            return frames

        widths, radii = self._airy_geometry(peaks[:, 23], peaks[:, 27])
        # Allocate for the *padded* square of the widest peak in each batch,
        # not the sum of its neighbors' individually smaller supports.
        order = np.argsort(-radii, kind="stable")
        widths, radii = widths[order], radii[order]
        peaks = peaks.index_select(0, torch.as_tensor(order, device=peaks.device))
        budget = _workspace_bytes(peaks.device)
        start = batch = 0
        while start < len(peaks):
            bytes_per_peak = _airy.workspace_per_peak(int(radii[start])) * memory_safety_factor
            size = max(1, int(budget // bytes_per_peak))
            end = min(start + size, len(peaks))
            group = peaks[start:end]
            kernels = _airy.kernels(
                widths[start:end],
                radii[start:end],
                self.gaussian_sigma,
                self.kernel_threshold,
                self.gaussian_kernel,
            )
            intensities = group[:, 29] * group[:, 21]
            kernels.mul_(intensities[:, None, None, None])
            self._deposit_kernels_batch(
                frames,
                kernels.to(render_dtype),
                group[:, 25] / self.pixel_size_z,
                group[:, 26] / self.pixel_size_y,
                render_dtype,
                frame_indices=group[:, 28].long(),
            )
            del kernels
            batch += 1
            if self._verbose:
                utils._print_progress(
                    end / len(peaks), f"[Nano] Batch {batch}, n={end - start}"
                )
            start = end

        # Bound convolution workspace to one frame, even for long scans.
        for i in range(frames_to_render):
            frames[i] = self._conv2d_gaussian_kernel(frames[i])
        return frames

    def _airy_kernel_batch(
        self, fwhm_rad: torch.Tensor, incident_angles: torch.Tensor
    ) -> torch.Tensor:
        """Return centered Airy kernels (N, 1, H, W) for FWHM in rad, angles in deg.

        The first zero lies at 1.1861 times the FWHM in pixels. Each sampled
        profile is normalized before cropping at the retained-energy threshold.
        """
        widths, radii = self._airy_geometry(fwhm_rad, incident_angles)
        return _airy.kernels(
            widths, radii, self.gaussian_sigma, self.kernel_threshold, self.gaussian_kernel
        )

    def _deposit_kernels_batch(
        self,
        tensor: torch.Tensor,
        kernels: torch.Tensor,
        centers_z: torch.Tensor,
        centers_y: torch.Tensor,
        render_dtype: torch.dtype,
        frame_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Deposit multiple kernels onto a tensor with sub-pixel precision.

        Uses bilinear interpolation (4 neighbors) for sub-pixel positioning,
        which is memory-efficient while preserving positional accuracy.

        Parameters
        ----------
        tensor : torch.Tensor
            Target tensor of shape ``(H, W)`` or ``(frames, H, W)``.
        kernels : torch.Tensor
            Batch of kernels to deposit, shape ``(N, 1, H, W)``.
        centers_z : torch.Tensor
            Z coordinates for kernel centers (in pixels, sub-pixel precision).
        centers_y : torch.Tensor
            Y coordinates for kernel centers (in pixels, sub-pixel precision).
        render_dtype : torch.dtype
            Data type for output values.
        frame_indices : torch.Tensor, optional
            Frame index per peak when depositing into a stack.

        Returns
        -------
        torch.Tensor
            Updated tensor with deposited kernels.
        """
        height, width = tensor.shape[-2:]
        kh, kw = kernels.shape[-2:]
        # Integer offsets leave the sub-pixel weights unchanged. Keep the
        # coordinates separable and scatter all frames in four fixed passes.
        cz = centers_z.double().view(-1, 1, 1)
        cy = centers_y.double().view(-1, 1, 1)
        z0, y0 = cz.floor().long(), cy.floor().long()
        dz, dy = cz - z0, cy - y0
        z = z0 + torch.arange(kh, device=tensor.device).view(1, -1, 1) - kh // 2
        y = y0 + torch.arange(kw, device=tensor.device).view(1, 1, -1) - kw // 2
        prefix = () if frame_indices is None else (frame_indices.view(-1, 1, 1),)
        for iz, wz in ((z, 1 - dz), (z + 1, dz)):
            for iy, wy in ((y, 1 - dy), (y + 1, dy)):
                valid = (iz >= 0) & (iz < height) & (iy >= 0) & (iy < width)
                values = kernels[:, 0] * (wz * wy)
                values.masked_fill_(~valid, 0)
                indices = prefix + (iz.clamp(0, height - 1), iy.clamp(0, width - 1))
                tensor.index_put_(indices, values.to(render_dtype), accumulate=True)
        return tensor

    # 5.c Projected volumes
    def _render_projected_volumes(
        self,
        peaks,
        beam,
        mesh_lab,
        rigid_body_motion,
        frames_to_render,
        render_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Render projected crystal volumes — the ``'macro'`` method.

        **Physical motivation (grains larger than the pixel size)**

        When a grain's linear dimension exceeds the detector pixel size,
        its diffraction spot is no longer point-like: different parts of
        the crystal illuminate different detector pixels, so the observed
        peak reproduces the *geometric shadow* of the illuminated crystal
        volume projected along the scattered wave-vector.  The per-pixel
        intensity is proportional to the path length of the scattered ray
        through the grain, i.e. the diffracting volume behind that pixel.

        This regime is relevant for coarse-grained metals and geological
        samples where individual grains span tens to hundreds of microns.
        The resulting images capture grain morphology, intra-granular
        orientation gradients, and spatial strain variations that are
        invisible to the point-like methods.

        **Implementation**

        For each peak the grain's tetrahedral mesh is rotated to its
        diffraction time, intersected with the beam footprint to form a
        convex hull, and then ray-traced: parallel rays along the
        scattered wave-vector are clipped against the hull to obtain
        per-pixel path lengths.  A Gaussian PSF convolution is applied
        afterwards.

        Parameters
        ----------
        peaks : torch.Tensor
            Processed peaks tensor with detector intersections and intensity
            factors.
        beam : Beam
            Beam object for computing convex hull intersections.
        mesh_lab : Mesh
            Mesh object containing tetrahedral element geometry.
        rigid_body_motion : RigidBodyMotion
            RigidBodyMotion object for transforming vertices.
        frames_to_render : int
            Number of frames to generate.
        render_dtype : torch.dtype
            Data type for rendered frames.

        Returns
        -------
        torch.Tensor
            Rendered diffraction frames with projected volumes, shape
            ``(frames, height, width)``.
        """
        frames_bundle = peaks[:, 28].unique()  # frame column is index 28

        # Early exit for empty peak list
        if peaks.shape[0] == 0:
            return torch.zeros(
                (
                    frames_to_render,
                    self.pixel_coordinates.shape[0],
                    self.pixel_coordinates.shape[1],
                ),
                device=self.det_corner_0.device,
                dtype=render_dtype,
            )

        device = peaks.device
        scattered_vectors = peaks[:, 13:16]

        # Get element indices from peaks (column 0: grain_index which maps to element)
        element_indices = peaks[:, 0].long()
        times = peaks[:, 6]
        # Initialize all frames to zeros so we can write directly by frame index
        diffraction_frames = torch.zeros(
            (
                frames_to_render,
                self.pixel_coordinates.shape[0],
                self.pixel_coordinates.shape[1],
            ),
            device=device,
            dtype=render_dtype,
        )

        # Get vertices for each peak and apply rigid body motion
        node_indices = mesh_lab.enod[element_indices]
        vertices = ensure_torch(mesh_lab.coord[node_indices])  # Shape: (N_peaks, 4, 3)

        # Apply rigid body motion to all vertices at their corresponding times
        # RigidBodyMotion handles (N, 4, 3) shape with per-vector times (N,)
        rotated_vertices = rigid_body_motion(vertices, times)  # Shape: (N_peaks, 4, 3)

        total_peaks = peaks.shape[0]
        processed_peaks = 0

        for frame_index in frames_bundle:
            # Initialize frame on same device as peaks
            frames = torch.zeros(
                (self.pixel_coordinates.shape[0], self.pixel_coordinates.shape[1]),
                device=device,
                dtype=render_dtype,
            )

            # Process each peak in this frame
            frame_mask = peaks[:, 28] == frame_index
            frame_peak_indices = torch.where(frame_mask)[0]

            for i, peak_idx in enumerate(frame_peak_indices):
                processed_peaks += 1
                # Show progress for verbose mode using a single continuous bar
                if self._verbose and total_peaks > 0:
                    progress_fraction = processed_peaks / total_peaks
                    utils._print_progress(
                        progress_fraction,
                        f"[Macro] Peak {processed_peaks}/{total_peaks}",
                    )

                # Compute convex hull intersection with beam
                hull = beam._intersect(rotated_vertices[peak_idx])

                if hull is not None:
                    # Create minimal projection context
                    proj_context = {
                        "convex_hull": hull,
                        "scattered_wave_vector": scattered_vectors[peak_idx],
                    }

                    # Project volume using only necessary data
                    box = self._get_projected_bounding_box(proj_context)
                    if box is not None:
                        # Keep projection in numpy for computation
                        projection = self._project_convex_hull(proj_context, box)
                        # Use pre-calculated intensity from peaks tensor
                        intensity = peaks[peak_idx, 29]  # intensity column is index 29

                        # Note: Infinite intensity peaks should already be filtered out
                        # by peaks_detector_intersection. This check is defensive.
                        if torch.isfinite(intensity):
                            projection_torch = ensure_torch(projection)
                            # projection is path length, multiply by pixel area to get volume
                            projected_volume = (
                                projection_torch * self.pixel_size_z * self.pixel_size_y
                            )
                            # Multiply intensity per volume by projected volume
                            result = (intensity * projected_volume).to(render_dtype)
                            frames[box[0] : box[1], box[2] : box[3]] += result

            # Apply Gaussian convolution for point spread function
            frames = self._conv2d_gaussian_kernel(frames)
            diffraction_frames[frame_index.long()] = frames

        return diffraction_frames

    def _project_convex_hull(
        self, proj_context: Dict[str, Any], box: Tuple[int, int, int, int]
    ) -> npt.NDArray:
        """Project convex hull onto detector region.

        Swithces between a sample driven and detector driven approcimation depending on
        the detector pixel size and the convex hull size. When the convex hull is large
        compared to the pixel size, the detector driven approach is used. This means that
        rays traced from pixel centroids are used as projection lines. When the convex
        hull is small compared to the pixel size, the sample driven approach is used. This
        means that points are sampled from the interior of the hull and used as projection lines.

        Parameters
        ----------
        proj_context : dict
            Dictionary containing:

            - ``'convex_hull'``: ConvexHull object to project.
            - ``'scattered_wave_vector'``: Direction of scattered wave.

        box : tuple of int
            ``(min_z, max_z, min_y, max_y)`` bounds for projection region.

        Returns
        -------
        torch.Tensor
            Array of projected fractional contribution to each detector pixel
            in the box. The sum total contribution is proportional to the
            volume of the convex hull.
        """

        # ConvexHull from scipy returns numpy, convert to torch
        hull = proj_context["convex_hull"]
        plane_normals = ensure_torch(hull.equations[:, 0:3])
        plane_offsets = ensure_torch(hull.equations[:, 3]).reshape(
            hull.equations.shape[0], 1
        )
        plane_points = -plane_offsets * plane_normals

        n_pixels_in_box = (box[1] - box[0]) * (box[3] - box[2])

        # Ray direction in torch
        scattered_vec = proj_context["scattered_wave_vector"]
        ray_direction = scattered_vec / torch.linalg.norm(scattered_vec)

        if n_pixels_in_box == 1:
            # tetra is fully contained in a detector pixel, use the volume of the tetra as intensity
            return torch.ones(1, 1) * proj_context["convex_hull"].volume
        elif (
            n_pixels_in_box <= 4
        ):  # tetra is small compared to the pixel size, adapt to sampling approach.
            # This is a decent approximation when the tetras are small in relation to the pixel size
            n_samples = (
                7 * n_pixels_in_box
            )  # TODO the ad-hoc number 7 here should perhaps be a parameter to give controll over the accuracy of the statistics.
            ray_points = utils._sample_convex_hull_3d(
                proj_context["convex_hull"], n_samples
            )
            ray_points.reshape(n_samples, 3)
            ray_points = ensure_torch(ray_points)

            clip_lengths = utils._clip_line_with_convex_polyhedron(
                ray_points, ray_direction, plane_points, plane_normals
            )
            # now map the clip lengths to the detector pixels
            ray_directions = torch.tile(ray_direction, (n_samples, 1))
            out = self._get_intersection(ray_directions, ray_points)
            zd = out[:, 0]
            yd = out[:, 1]

            row_index = ensure_numpy(zd / self.pixel_size_z).astype(int) - box[0]
            col_index = ensure_numpy(yd / self.pixel_size_y).astype(int) - box[2]

            box_intensities = np.zeros((box[1] - box[0], box[3] - box[2]))
            np.add.at(box_intensities, (row_index, col_index), clip_lengths)
            box_intensities /= box_intensities.sum()
            box_intensities *= proj_context["convex_hull"].volume

            return ensure_torch(box_intensities)

        else:
            # This is a good approximation when the tetras are large in relation to the pixel size
            # Get pixel coordinates and project on pixel centorid ray-lines
            pixel_coords = self.pixel_coordinates[box[0] : box[1], box[2] : box[3], :]
            ray_points = pixel_coords.reshape((box[1] - box[0]) * (box[3] - box[2]), 3)

            clip_lengths = utils._clip_line_with_convex_polyhedron(
                ray_points, ray_direction, plane_points, plane_normals
            )

            # ensure that scattering is proportional to the material volume
            # that is scattering.
            clip_lengths /= clip_lengths.sum()
            clip_lengths *= proj_context["convex_hull"].volume
            clip_lengths = clip_lengths.reshape(box[1] - box[0], box[3] - box[2])

        return clip_lengths

    # ------------------------------------------------------------------
    # 6. Convolution / kernel helpers
    # ------------------------------------------------------------------
    def _conv2d_gaussian_kernel(self, frames: torch.Tensor) -> torch.Tensor:
        """Apply the point spread function to detector frames using Gaussian convolution.

        Parameters
        ----------
        frames : torch.Tensor
            Input frames to convolve, shape ``(H, W)``, ``(N, H, W)``, or
            ``(N, C, H, W)``.

        Returns
        -------
        torch.Tensor
            Convolved frames with same shape as input.
        """
        frames = frames.double() if torch.is_tensor(frames) else ensure_torch(frames)

        input_dims = frames.ndim
        if input_dims == 2:
            frames = frames.unsqueeze(0).unsqueeze(0)
        elif input_dims == 3:
            frames = frames.unsqueeze(1)

        kernel = self.gaussian_kernel.to(frames).unsqueeze(0).unsqueeze(0)
        kernel_padding = kernel.shape[-1] // 2

        with torch.no_grad():
            output = torch.nn.functional.conv2d(
                frames, weight=kernel, padding=kernel_padding
            )

        if input_dims == 2:
            output = output.squeeze(0).squeeze(0)
        elif input_dims == 3:
            output = output.squeeze(1)

        return output

    def _generate_gaussian_kernel(self) -> torch.Tensor:
        """Generate a normalized 2D Gaussian kernel with dynamic size.

        The kernel size is determined by the ``kernel_threshold`` attribute,
        expanding until the Gaussian tail drops below the threshold.

        Returns
        -------
        torch.Tensor
            2D Gaussian kernel of shape ``(H, W)``, normalized to sum to 1.
        """
        # Get device from det_corner_0 to ensure kernel is on same device
        dev = self.det_corner_0.device

        if self.gaussian_sigma == 0:
            return self.det_corner_0.new_ones((1, 1))
        sigma = ensure_torch(self.gaussian_sigma).to(dev)
        threshold = self.kernel_threshold

        radius = 1
        while radius <= self._max_gaussian_kernel_radius:
            value = torch.exp(-(radius**2) / (2 * sigma**2))
            if value < threshold / 2:
                break
            radius += 1
        radius = min(radius, self._max_gaussian_kernel_radius)

        kernel_size = 2 * radius + 1

        ax = torch.arange(kernel_size, dtype=torch.float64, device=dev) - radius
        xx, yy = torch.meshgrid(ax, ax, indexing="ij")
        kernel = torch.exp(-(xx**2 + yy**2) / (2 * sigma**2))
        kernel /= kernel.sum()

        return kernel  # Return as (H,W) instead of (1,1,H,W)

    # ------------------------------------------------------------------
    # 7. Deprecated methods (clearly separated)
    # ------------------------------------------------------------------
    # DEPRECATED METHODS - TO BE REMOVED IN FUTURE VERSION

    def _ray_detector_intersection(
        self, origin: np.ndarray, direction: np.ndarray
    ) -> Optional[np.ndarray]:
        """Find where a ray intersects the detector plane.

        .. deprecated::
            This method is deprecated and will be removed in a future version.

        Parameters
        ----------
        origin : numpy.ndarray
            Ray origin point, shape ``(3,)``.
        direction : numpy.ndarray
            Normalized ray direction, shape ``(3,)``.

        Returns
        -------
        numpy.ndarray or None
            3D intersection point, or ``None`` if no intersection exists.
        """
        # Detector plane equation: dot(point - det_corner_0, normal) = 0
        # Ray equation: point = origin + t * direction

        normal = ensure_numpy(self.normal)
        corner = ensure_numpy(self.det_corner_0)

        denom = np.dot(direction, normal)

        if abs(denom) < 1e-10:
            return None  # Ray parallel to plane

        t = np.dot(corner - origin, normal) / denom

        if t < 0:
            return None  # Intersection behind ray origin

        intersection = origin + t * direction
        return intersection

    def _world_to_pixel_coords(
        self, world_point: np.ndarray
    ) -> Optional[Tuple[float, float]]:
        """Convert 3D world coordinates to 2D pixel coordinates.

        .. deprecated::
            This method is deprecated and will be removed in a future version.

        Parameters
        ----------
        world_point : numpy.ndarray
            3D point in lab frame, shape ``(3,)``.

        Returns
        -------
        tuple of float or None
            ``(z_pixel, y_pixel)`` coordinates, or ``None`` if outside detector.
        """
        corner = ensure_numpy(self.det_corner_0)
        zdhat = ensure_numpy(self.zdhat)
        ydhat = ensure_numpy(self.ydhat)

        # Vector from detector corner to point
        v = world_point - corner

        # Project onto detector axes
        z_coord = np.dot(v, zdhat)
        y_coord = np.dot(v, ydhat)

        # Convert to pixel coordinates
        z_pixel = z_coord / float(self.pixel_size_z)
        y_pixel = y_coord / float(self.pixel_size_y)

        # Check bounds
        if (
            z_pixel < 0
            or z_pixel >= self.pixel_coordinates.shape[0]
            or y_pixel < 0
            or y_pixel >= self.pixel_coordinates.shape[1]
        ):
            return None

        return (z_pixel, y_pixel)

    def _compute_pixel_path_length(
        self, ray_point: np.ndarray, ray_direction: np.ndarray, hull
    ) -> float:
        """Compute exact path length of ray through convex hull.

        .. deprecated::
            This method is deprecated and will be removed in a future version.

        Parameters
        ----------
        ray_point : numpy.ndarray
            3D starting point of ray (pixel position).
        ray_direction : numpy.ndarray
            Normalized ray direction (scattered wave direction).
        hull : ConvexHull
            ConvexHull object from beam intersection.

        Returns
        -------
        float
            Path length through hull in microns.
        """
        # Use existing utility function for ray-polyhedron intersection
        from scipy.spatial import ConvexHull as SciPyConvexHull

        # Get hull faces (planes)
        hull_points = ensure_numpy(hull.points)
        try:
            scipy_hull = SciPyConvexHull(hull_points)
        except:
            return 0.0

        # Get plane normals and points
        plane_normals = scipy_hull.equations[:, :3]  # (n_faces, 3)
        plane_offsets = scipy_hull.equations[:, 3]  # (n_faces,)

        # Plane points (any point on each plane)
        plane_points = hull_points[scipy_hull.simplices[:, 0]]  # (n_faces, 3)

        # Convert to torch for utility function
        ray_point_torch = ensure_torch(ray_point).unsqueeze(0)  # (1, 3)
        ray_direction_torch = ensure_torch(ray_direction).unsqueeze(0)  # (1, 3)
        plane_points_torch = ensure_torch(plane_points)
        plane_normals_torch = ensure_torch(plane_normals)

        # Compute clip length
        clip_lengths = utils._clip_line_with_convex_polyhedron(
            ray_point_torch,
            ray_direction_torch,
            plane_points_torch,
            plane_normals_torch,
        )

        return float(clip_lengths[0])
