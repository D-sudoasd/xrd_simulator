"""CPU Gaussian dispatch, including the detector's clipped, overlapping supports."""

import numpy as np
import pytest
import torch

from xrd_simulator import _gaussian


SHAPE = (120, 160)


@pytest.fixture
def inputs():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.device("cpu"):
            yield (
                torch.tensor([[52.0, 56.0], [62.25, 65.75], [62.25, 65.75], [500.0, -30.0], [52.0, 56.0]]),
                torch.tensor([2.0, 0.75, 1.125, 29.0, 4.0]),
                torch.tensor([[[1, 0], [0, 1]], [[2, 1], [1, 2]], [[2, 1], [1, 2]],
                              [[1, 0], [0, 1]], [[1, 0], [0, 1]]]) / 1024,
                torch.tensor([4.0, 3.0, 4.5, 5.0, 0.0]),
            )
    finally:
        torch.set_default_dtype(previous)


def _render(values, budget=128 << 20):
    return _gaussian.render(SHAPE, *values, 32, budget)


def _dense(values):
    # Independently evaluate the full panel, with no bounding boxes.
    z, y = np.indices(SHAPE)
    expected = np.zeros(SHAPE)
    for (u, v), scale, precision, limit in zip(*(x.numpy() for x in values)):
        delta = np.stack([z - u, y - v])
        arg = np.einsum("ipq,ij,jpq->pq", delta, precision, delta)
        expected += np.where(arg < limit, scale * np.exp(-arg), 0)
    return expected


def test_wide_cpu_footprints_avoid_per_pixel_search(inputs, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Broad CPU spots should not gather parameters per pixel")

    expected = _dense(inputs)
    monkeypatch.setattr(torch, "searchsorted", unexpected)
    with np.errstate(all="raise"):
        actual = _render(inputs)
    assert actual.dtype == torch.float64 and actual.device.type == "cpu"
    assert actual[116, 56] == 0 and actual[115, 56] > 0
    np.testing.assert_array_equal(actual.numpy() == 0, expected == 0)
    np.testing.assert_allclose(actual.numpy(), expected, rtol=2e-12, atol=2e-14)


@pytest.mark.parametrize("kind", ["tight", "narrow", "float32"])
def test_keep_tensor_blocks_if_needed(inputs, kind, monkeypatch):
    ranges = []
    original = torch.searchsorted

    def record(ends, pixels, **kwargs):
        ranges.append(len(pixels))
        return original(ends, pixels, **kwargs)

    budget = 1024 * 256 if kind == "tight" else 128 << 20
    if kind == "narrow":
        inputs = tuple(x.repeat_interleave(128, dim=0) for x in inputs)
        inputs[2].mul_(1024)
    if kind == "float32":
        torch.set_default_dtype(torch.float32)
    monkeypatch.setattr(torch, "searchsorted", record)
    actual = _render(inputs, budget)
    assert ranges and max(ranges) <= budget // 256
    assert actual.dtype == torch.get_default_dtype()
    np.testing.assert_allclose(actual.numpy(), _dense(inputs), rtol=2e-7, atol=2e-14)


def test_wide_cpu_spots_preserve_gradients(inputs):
    centers, scales, precision, limit = inputs
    factors = scales.clone().requires_grad_()
    weights = _render((centers, factors, precision, limit))
    grad, = torch.autograd.grad(weights.sum(), factors)
    torch.testing.assert_close(grad @ scales, weights.sum())
    assert torch.all(grad[:3] > 0) and torch.all(grad[3:] == 0)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(scales, torch.ones_like(scales))
        output = _render((centers, dual, precision, limit))
        _, tangent = torch.autograd.forward_ad.unpack_dual(output)
        torch.testing.assert_close(tangent.sum(), grad.sum())


def test_moderate_spots_use_the_existing_thread_pool(inputs, monkeypatch):
    values = (
        torch.full((12, 2), 48.0), torch.ones(12),
        torch.eye(2).expand(12, 2, 2) / 64, torch.full((12,), 4.0),
    )
    search = torch.searchsorted
    batches = []

    def record(*args, **kwargs):
        batches.append(len(args[1]))
        return search(*args, **kwargs)

    # Exercise the decision without changing the process-wide thread count.
    monkeypatch.setattr(torch, "searchsorted", record)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    serial = _render(values)
    assert not batches
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    parallel = _render(values)
    assert sum(batches) == 12 * 33**2
    torch.testing.assert_close(serial, parallel, rtol=2e-12, atol=2e-14)
    assert torch.equal(serial == 0, parallel == 0)
