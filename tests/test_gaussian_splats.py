"""Check Gaussian projection independently of the tile grid and compute device."""

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from xfab.tools import form_b_mat

from xrd_simulator import configure_device, get_selected_device
from xrd_simulator.beam import GaussianBeam
from xrd_simulator.detector import Detector
from xrd_simulator.gaussian_crystal_model import GaussianPolycrystal, GaussianSubgrain
from xrd_simulator.phase import Phase
from xrd_simulator.utils import ensure_torch


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def device(request):
    # All modules are imported before the device is chosen.
    previous = get_selected_device()
    try:
        assert configure_device(request.param, verbose=False) == request.param
        yield request.param
    finally:
        configure_device(previous, verbose=False)


def quartz(spacing=(3.0, 3.0), position=(0.0, 0.0, 0.0), rotation=None, grains=1):
    """Put the (120) reflection at the center, with the outgoing ray in the XZ plane."""
    phase = Phase([4.926, 4.926, 5.4189, 90.0, 90.0, 120.0], "P3221")
    q = form_b_mat(phase.unit_cell) @ np.array([1.0, 2.0, 0.0])
    theta = np.arcsin(np.linalg.norm(q) / (4 * np.pi))
    target = np.array([-np.sin(theta), 0.0, np.cos(theta)])
    orientation = Rotation.align_vectors(target[None], q[None] / np.linalg.norm(q))[0].as_matrix()
    if rotation is not None:
        orientation = rotation @ orientation
    # Isotropic tensors make the rotation of an individual grain unambiguous.
    parts = [
        GaussianSubgrain(
            phase=phase,
            position=np.asarray(position) + [0.0, i * 2.0, 0.0],
            orientation=orientation,
            shape_tensor=ensure_torch(np.eye(3) * 6.0**2),
            misorientation_tensor=ensure_torch(np.eye(3) * 0.0008**2),
        )
        for i in range(grains)
    ]
    sample = GaussianPolycrystal(parts, max_misorientation=0.003)
    mid = np.array([1.0, 0.0, np.tan(2 * theta)]) * 1e4
    z = np.array([0.0, 0.0, spacing[0] * 24])
    y = np.array([0.0, spacing[1] * 35, 0.0])
    return sample, Detector(mid - z - y, mid - z + y, mid + z - y, n_pixels=(48, 70))


def illumination(elliptical=False):
    limits = {}
    if elliptical:
        limits.update(
            long_axis_width=22.0, short_axis_width=12.0,
            long_axis_direction=[0, 1, 0], short_axis_direction=[0, 0, 1],
        )
    return GaussianBeam([0, 0, 0], [1, 0, 0], 1.0, [0, 1, 0], **limits)


def test_unequal_pixel_pitches_preserve_the_physical_peak(device):
    # Compare the same physical positions sampled at two detector resolutions.
    sample, detector = quartz(spacing=(2.0, 4.0))
    _, uniform = quartz(spacing=(2.0, 2.0))
    image = sample.diffract(illumination(), detector, threshold=10.0)
    ref = sample.diffract(illumination(), uniform, threshold=10.0)
    assert image.device.type == device and image.shape == (48, 70)
    assert image.max() > 0 and divmod(image.argmax().item(), 70) == (24, 35)
    torch.testing.assert_close(image[:, 18:53], ref[:, 1::2], rtol=2e-10, atol=5e-10)


def test_translate_geometry_matches_moving_the_grain(device):
    shift = np.array([0.0, 12.0, -15.0])
    sample, panel = quartz()
    displaced, _ = quartz(position=shift)
    fixed = sample.diffract(illumination(), panel, sample_translation=shift, threshold=10.0)
    moved = displaced.diffract(illumination(), panel, threshold=10.0)
    assert divmod(moved.argmax().item(), 70) == (19, 39)
    torch.testing.assert_close(fixed, moved, rtol=2e-10, atol=5e-10)


def test_rotate_geometry_also_transforms_polarization(device):
    rotation = Rotation.from_rotvec([0.003, 0.00015, 0.00013]).as_matrix()
    sample, panel = quartz()
    oriented, _ = quartz(rotation=rotation)
    beam = illumination(elliptical=True)
    fixed = sample.diffract(beam, panel, sample_orientation=rotation, threshold=10.0)
    moved = oriented.diffract(beam, panel, threshold=10.0)
    assert torch.isfinite(fixed).all() and moved.max() > 0
    torch.testing.assert_close(fixed, moved, rtol=2e-10, atol=5e-10)


def test_batches_and_empty_intersection(device):
    sample, panel = quartz(grains=5)
    beam = illumination(elliptical=True)
    ref = sample.diffract(beam, panel, threshold=10.0)
    assert torch.isfinite(ref).all() and ref.max() > 0
    for n in (1, 2, 5):
        result = sample.diffract(beam, panel, threshold=10.0, peaks_batch_size=n)
        torch.testing.assert_close(result, ref, rtol=2e-12, atol=2e-14)
    empty = sample.diffract(beam, panel, sample_translation=[0.0, 1e5, 0.0])
    assert empty.device.type == device and empty.shape == ref.shape and not empty.any()
    with pytest.raises(ValueError, match="peaks_batch_size"):
        sample.diffract(beam, panel, peaks_batch_size=0)


def small_panel():
    return Detector([10, 0, 0], [10, 29, 0], [10, 0, 17], n_pixels=(17, 29))


def test_rotated_splats_match_dense_pixels_under_clipping_and_chunking(device, monkeypatch):
    panel = small_panel()
    z, y = np.indices(panel.shape)
    rng = np.random.default_rng(13)
    centers = rng.uniform([-10, -12], [25, 38], (27, 2))
    centers[:4] = [[0, 0], [16.5, 28.0], [4.1, 12.0], [4.1, 12.0]]
    axes = rng.normal(size=(len(centers), 2, 2))
    precision = axes @ axes.transpose(0, 2, 1) + np.eye(2) * 0.08
    precision[0] = [[0.04, 0.039], [0.039, 0.04]]
    intensity = rng.uniform(0.01, 2.0, len(axes))
    cutoff = rng.uniform(0.1, 12.0, len(axes))
    expected = np.zeros(panel.shape)
    for (u, v), p, scale, t in zip(centers, precision, intensity, cutoff):
        delta = np.stack([z - u, y - v])
        arg = np.einsum("ipq,ij,jpq->pq", delta, p, delta)
        expected += np.where(arg < t, scale * np.exp(-arg), 0)
    args = tuple(map(ensure_torch, [centers, intensity, precision, cutoff]))
    for patch in (17, 32):
        image = panel.render_gaussian_splats(*args, patch_size=patch)
        assert image.device.type == device
        np.testing.assert_allclose(image.cpu().numpy(), expected, rtol=2e-12, atol=2e-14)
    monkeypatch.setattr("xrd_simulator.detector._workspace_bytes", lambda _: 16384)
    small = panel.render_gaussian_splats(*args, patch_size=7)
    np.testing.assert_allclose(small.cpu().numpy(), expected, rtol=2e-12, atol=2e-14)


def test_strict_threshold_and_empty_pixels(device):
    panel = small_panel()
    center = ensure_torch([[3.0, 4.0]])
    args = (center, ensure_torch([2.0]), torch.eye(2).unsqueeze(0), ensure_torch([4.0]))
    image = panel.render_gaussian_splats(*args)
    assert image[3, 4] == 2 and image[5, 4] == 0 and image[3, 2] == 0
    assert torch.count_nonzero(image).item() == 9
    empty = panel.render_gaussian_splats(*(value[:0] for value in args))
    assert empty.shape == image.shape and not empty.any()
    assert not panel.render_gaussian_splats(*args[:3], ensure_torch([0.0])).any()


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
def test_invalid_concentration_is_not_a_blank_image(device, bad):
    with pytest.raises(ValueError, match="concentration"):
        small_panel().render_gaussian_splats(
            ensure_torch([[1.0, 2.0]]), ensure_torch([1.0]),
            ensure_torch([[[bad, 0.0], [0.0, 1.0]]]), ensure_torch([5.0]),
        )


def test_grain_and_plane_chunks_preserve_order(device, monkeypatch):
    sample, panel = quartz(grains=3)
    beam = illumination()
    full = sample.diffract(beam, panel, threshold=10.0)
    assert full.max() > 0
    # Force a single grain to span several reflection batches.
    monkeypatch.setattr("xrd_simulator.gaussian_crystal_model._workspace_bytes", lambda _: 128 * 37)
    tiny = sample.diffract(beam, panel, threshold=10.0)
    torch.testing.assert_close(tiny, full, rtol=2e-12, atol=2e-14)


def test_pole_scale_tracks_grain_volume_and_map_matches_dense(device):
    phase = Phase([4.926, 4.926, 5.4189, 90.0, 90.0, 120.0], "P3221")
    sample = GaussianPolycrystal([
        GaussianSubgrain(phase, shape_tensor=(np.eye(3) * radius**2))
        for radius in (1.0, 2.0)
    ])
    poles, scale, projected = sample.splat_onto_polefigure((1, 0, 0))
    assert poles.device.type == scale.device.type == projected.device.type == device
    # Doubling all three linear dimensions multiplies integrated intensity by eight.
    torch.testing.assert_close(scale[1], 8 * scale[0], rtol=2e-12, atol=2e-14)
    image, polar, azimuth = sample.render_polefigure((1, 0, 0), resolution_in_degrees=10.0)
    y = np.stack((np.sin(polar) * np.cos(azimuth), np.sin(polar) * np.sin(azimuth), np.cos(polar)), axis=-1)
    args = np.einsum("rci,gsij,rcj->gsrc", y, projected.cpu().numpy(), y)
    expected = (np.exp(-args) * scale.cpu().numpy()[:, :, None, None]).sum(axis=(0, 1))
    assert expected.max() > 0 and image.device.type == device
    np.testing.assert_allclose(image.cpu().numpy(), expected, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(image[0].cpu().numpy(), image[-1].cpu().numpy(), atol=2e-12)


def test_null_pole_is_not_a_direction(device):
    sample, _ = quartz()
    with pytest.raises(ValueError, match="hkl"):
        sample.splat_onto_polefigure((0, 0, 0))


@pytest.mark.parametrize("name", ["shape_tensor", "misorientation_tensor"])
def test_corrupt_covariance_is_rejected(device, name):
    phase = Phase([4.926, 4.926, 5.4189, 90.0, 90.0, 120.0], "P3221")
    for invalid in (np.diag([1.0, -2.0, -3.0]), np.diag([1.0, 2.0, np.nan]),
                    np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)):
        with pytest.raises(ValueError, match=name):
            GaussianPolycrystal([GaussianSubgrain(phase, **{name: invalid})])


def test_exact_bragg_direction_has_zero_log_penalty(device):
    from xrd_simulator.laue import _get_diffraction_arcsegment

    theta = 0.217
    incident = ensure_torch([1.0, 0.0, 0.0])
    target = ensure_torch([[-np.sin(theta), 0.0, np.cos(theta)]])
    vectors = (4 * np.pi * np.sin(theta)) * target
    precision = torch.eye(3).unsqueeze(0) * 1.0e8
    expected = ensure_torch([[np.cos(2 * theta), 0.0, np.sin(2 * theta)]])
    directions, log_factor, norm, _ = _get_diffraction_arcsegment(vectors, precision, incident, 1.0)
    torch.testing.assert_close(directions, expected, rtol=2e-14, atol=2e-14)
    # At the exact Bragg position the angular residual vanishes even for a
    # very narrow rocking curve. The remaining error should be quadratic.
    assert abs(log_factor.item()) < 1e-20
    torch.testing.assert_close(norm, ensure_torch([2e4]), rtol=2e-14, atol=2e-14)
