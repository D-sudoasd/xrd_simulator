"""Detector regressions using an independent, full 2-D real-space reference."""

import numpy as np
import pytest
import torch
from scipy.signal import convolve2d
from scipy.special import j1

from xrd_simulator import configure_device, get_selected_device, utils
from xrd_simulator import detector as detector_module
from xrd_simulator.detector import Detector


@pytest.fixture(params=["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"])
def panel(request):
    previous = get_selected_device()
    try:
        assert configure_device(request.param, verbose=False) == request.param
        yield Detector(
            np.array([100.0, -32.0, -32.0]),
            np.array([100.0, 32.0, -32.0]),
            np.array([100.0, -32.0, 32.0]),
            n_pixels=64,
        )
    finally:
        configure_device(previous, verbose=False)


def peaks_for(panel, widths):
    data = torch.zeros((len(widths), 25), dtype=torch.float64)
    data[:, 5] = data[:, 13] = data[:, 19] = data[:, 20] = 1
    data[:, 21] = 0.2
    distance = torch.linalg.norm(panel.det_corner_0)
    data[:, 23] = torch.tensor(widths, dtype=data.dtype) / 1.1861 / distance
    return {"peaks": data, "columns": list(map(str, range(25))), "verbose": False}


def reference(width, psf, sigma=1.0, threshold=0.02):
    if width < 0.5:
        values = psf
    else:
        radius = min(128, max(8, int(np.ceil(4 * width))))
        z, y = np.mgrid[-radius : radius + 1, -radius : radius + 1]
        x = 3.8317 * np.hypot(z, y) / width
        x[radius, radius] = 1
        values = (2 * j1(x) / x) ** 2
        values[radius, radius] = 1
        if width < sigma:
            values *= np.exp(-(z**2 + y**2) / (2 * sigma**2))
    values = values / values.sum()
    center = len(values) // 2
    for r in range(1, center + 1):
        window = slice(center - r, center + r + 1)
        cropped = values[window, window]
        if cropped.sum() >= 1 - threshold:
            return cropped
    return values


def test_profiles_use_integer_pixels_and_individual_support(panel):
    widths = [0.0, 0.7, 1.25, 2.35, 3.125, 4.5, 3.01, 36.0]
    radians = peaks_for(panel, widths)["peaks"][:, 23]
    mixed = panel._airy_kernel_batch(radians, torch.zeros_like(radians))
    assert mixed.device == panel.det_corner_0.device
    assert mixed.dtype == torch.float64
    for i, width in enumerate(widths):
        one = panel._airy_kernel_batch(radians[i : i + 1], radians.new_zeros(1))
        ref = reference(width, panel.gaussian_kernel.cpu().numpy())
        np.testing.assert_allclose(one[0, 0].cpu(), ref, rtol=1e-12, atol=1e-15)
        pad = (mixed.size(-1) - len(ref)) // 2
        np.testing.assert_allclose(
            mixed[i, 0].cpu(), np.pad(ref, pad), rtol=1e-12, atol=1e-15
        )


def test_fractional_width_has_no_pixel_shift(panel):
    frames, _ = panel.render(peaks_for(panel, [2.35]), method="nano")
    image = frames[0].cpu().numpy()
    assert image.sum() > 0
    z, y = np.indices(image.shape)
    for coordinate in (z, y):
        centroid = (image * coordinate).sum() / image.sum()
        assert centroid == pytest.approx(32.0, abs=1e-11)


def test_frame_assignment_bilinear_clipping_and_psf(panel, monkeypatch):
    widths = [2.35, 0.3, 4.5, 1.25]
    cfg = peaks_for(panel, widths)
    rows = cfg["peaks"]
    positions = [(0.25, 0.75), (31.0, 47.5), (63.75, 62.75), (30.375, 47.5)]
    rows[:, 6] = torch.tensor([0.0, 0.5, 0.51, 1.0])
    rows[:, 18] = torch.tensor([z - 32 for z, _ in positions])
    rows[:, 17] = torch.tensor([y - 32 for _, y in positions])
    rows[:, 5] = torch.tensor([1.0, 4.0, 2.0, 3.0])
    expected = np.zeros((2, 64, 64))
    psf = panel.gaussian_kernel.cpu().numpy()
    for i, (z, y) in enumerate(positions):
        kernel = reference(widths[i], psf) * float(rows[i, 5] * rows[i, 21])
        r = len(kernel) // 2
        for dz, dy in np.ndindex(kernel.shape):
            for a, b in np.ndindex(2, 2):
                iz, iy = int(z) + a, int(y) + b
                weight = (1 - abs(z - iz)) * (1 - abs(y - iy))
                zz, yy = iz + dz - r, iy + dy - r
                if 0 <= zz < 64 and 0 <= yy < 64:
                    expected[i // 2, zz, yy] += kernel[dz, dy] * weight
    ref = np.stack([convolve2d(frame, psf, mode="same") for frame in expected])
    normal, out = panel.render(cfg, 2, method="nano")
    assert out["peaks"][:, 28].tolist() == [0, 0, 1, 1]
    np.testing.assert_allclose(normal.cpu(), ref, rtol=1e-12, atol=1e-15)
    monkeypatch.setattr(
        detector_module, "return_device_memory",
        lambda *a, **kw: {"free_gb": 1e-9, "available_gb": 1.0},
    )
    limited, _ = panel.render(cfg, 2, method="nano")
    np.testing.assert_allclose(limited.cpu(), ref, rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("volumes", [[], [0.2], [0.0001], [0.0001, 0.2]])
def test_auto_dtype_and_empty_groups(panel, volumes):
    cfg = peaks_for(panel, [2.35] * len(volumes))
    cfg["peaks"][:, 21] = torch.tensor(volumes)
    frames, _ = panel.render(cfg, 2, render_dtype=torch.float32)
    assert frames.dtype == torch.float32
    assert frames.shape == (2, 64, 64)
    assert frames.device == panel.det_corner_0.device
    expected = torch.zeros_like(frames)
    for i, volume in enumerate(volumes):
        one = dict(cfg, peaks=cfg["peaks"][i : i + 1])
        method = "nano" if volume < 0.001 else "micro"
        contribution, _ = panel.render(one, 2, method, render_dtype=torch.float32)
        expected += contribution
    torch.testing.assert_close(frames, expected, rtol=0, atol=0)


def test_auto_does_not_count_a_grain_twice(panel, monkeypatch):
    cfg = peaks_for(panel, [2.35])
    cfg["peaks"][:, 21] = 0.0005
    marker = cfg["peaks"].new_ones((1, 64, 64))

    def macro(group, *args):
        assert len(group) == 1
        return marker.clone()

    monkeypatch.setattr(panel, "_render_projected_volumes", macro)
    frames, _ = panel.render(cfg, macro_grain_limit=0.0003)
    torch.testing.assert_close(frames, marker, rtol=0, atol=0)


def test_cuda_free_memory_includes_other_processes(monkeypatch):
    monkeypatch.setattr(utils, "get_selected_device", lambda: "cuda")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (2 << 30, 8 << 30))
    report = utils.return_device_memory()
    assert report == {"device": "cuda:1", "free_gb": 2.0, "available_gb": 8.0}


def test_oblique_angles_symmetric_and_float32_inputs(panel):
    cfg = peaks_for(panel, [1.175, 1.175])
    radians = cfg["peaks"][:, 23]
    profiles = panel._airy_kernel_batch(radians, radians.new_tensor([60, 120]))
    ref = reference(2.35, panel.gaussian_kernel.cpu().numpy())
    for kernel in profiles:
        np.testing.assert_allclose(kernel[0].cpu(), ref, rtol=1e-12, atol=1e-15)
    cfg["peaks"] = cfg["peaks"].float()
    frames, _ = panel.render(cfg, method="nano")
    assert frames.dtype == torch.float32
    assert torch.isfinite(frames).all() and frames.sum() > 0


@pytest.mark.parametrize("width", [-0.01, float("nan"), float("inf")])
def test_invalid_width_is_not_a_gaussian_or_a_corrupt_frame(panel, width):
    with pytest.raises(ValueError, match="first-zero radii"):
        panel.render(peaks_for(panel, [width]), method="nano")


def test_zero_sigma_and_zero_threshold(panel):
    detector = Detector(
        panel.det_corner_0, panel.det_corner_1, panel.det_corner_2,
        n_pixels=64, gaussian_sigma=0.0, kernel_threshold=0.0,
    )
    cfg = peaks_for(detector, [0.0, 2.35])
    kernels = detector._airy_kernel_batch(
        cfg["peaks"][:, 23], torch.zeros_like(cfg["peaks"][:, 23])
    )
    assert kernels.shape == (2, 1, 257, 257)
    assert kernels[0, 0, 128, 128] == 1
    np.testing.assert_allclose(kernels.sum((1, 2, 3)).cpu(), 1.0, rtol=1e-14)
    assert torch.isfinite(detector.render(cfg, method="nano")[0]).all()


def test_micro_limited_workspace_preserves_pixel_weights(panel, monkeypatch):
    cfg = peaks_for(panel, [1.0] * 16)
    cfg["peaks"][:, 17] = torch.linspace(-32, 31.75, 16)
    cfg["peaks"][:, 18] = torch.linspace(31.75, -32, 16)
    cfg["peaks"][:, 6] = torch.linspace(0, 1, 16)
    expected, _ = panel.render(cfg, 3, "micro")
    monkeypatch.setattr(
        detector_module, "return_device_memory",
        lambda *_: {"free_gb": 1e-9, "available_gb": 1.0},
    )
    limited, _ = panel.render(cfg, 3, "micro")
    torch.testing.assert_close(limited, expected, rtol=1e-14, atol=1e-15)
    assert torch.all(limited.sum((1, 2)) > 0)


def test_budget_converts_gib_and_distinguishes_unknown_from_full(monkeypatch):
    report = {"free_gb": 0.125, "available_gb": 8.0}
    monkeypatch.setattr(detector_module, "return_device_memory", lambda _: report)
    device = torch.device("cuda:2")
    assert detector_module._workspace_bytes(device) == 32 << 20
    report["free_gb"] = 0
    assert detector_module._workspace_bytes(device) == 0
    report["available_gb"] = 0
    assert 0 < detector_module._workspace_bytes(device) <= 32 << 20


def test_cuda_memory_query_failure_does_not_substitute_host_ram(monkeypatch):
    def unavailable(index):
        assert index == 2
        raise RuntimeError("memory API unavailable")

    monkeypatch.setattr(torch.cuda, "mem_get_info", unavailable)
    assert utils.return_device_memory("cuda:2") == {
        "device": "cuda:2", "available_gb": 0.0, "free_gb": 0.0
    }
