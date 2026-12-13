"""Reflection identity and independent complex structure-factor checks."""

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from xfab import sg, structure, tools

from xrd_simulator import structure_factors as factors, utils
from xrd_simulator.phase import Phase

CELL = [4.926, 4.926, 5.4189, 90.0, 90.0, 120.0]
QUARTZ = str(Path(__file__).parent / "data" / "quartz.cif")
DEVICES = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _sorted(rows):
    return rows[np.lexsort(rows.T[::-1])]


@pytest.mark.parametrize("number,cell", [
    (1, [4.5, 5.1, 6.3, 79, 101, 83]),
    (14, [4.5, 5.1, 6.3, 90, 101, 90]),
    (62, [4.5, 5.1, 6.3, 90, 90, 90]),
    (136, [4.5, 4.5, 6.3, 90, 90, 90]),
    (155, CELL), (194, CELL), (225, [5, 5, 5, 90, 90, 90]),
])
def test_repeated_plane_order_and_signed_multiplicity(number, cell):
    name = sg.sg(sgno=number).name
    phase = Phase(cell, name)
    saved = np.random.get_state()
    try:
        np.random.seed(622)
        expected = tools.genhkl_all(cell, 0.0, np.sin(0.39), sgname=name)
        before = np.random.get_state()
        phase._setup_diffracting_planes(1.0, 0.0, 0.39)
        first = phase.miller_indices.copy()
        np.testing.assert_array_equal(_sorted(first), _sorted(expected))
        after = np.random.get_state()
        assert all(np.array_equal(a, b) for a, b in zip(before, after))
        np.random.seed(40)
        phase._setup_diffracting_planes(1.0, 0.0, 0.39)
        np.testing.assert_array_equal(first, phase.miller_indices)
    finally:
        np.random.set_state(saved)


def test_cif_failure_keeps_previous_pairs(monkeypatch):
    phase = Phase(CELL, "P3221", QUARTZ)
    phase._setup_diffracting_planes(1.0, 0, 0.4)
    old = phase.miller_indices, phase.structure_factors

    def unreadable(path):
        raise OSError("interrupted read")

    monkeypatch.setattr(utils, "_cif_open", unreadable)
    with pytest.raises(OSError, match="interrupted read"):
        phase._setup_diffracting_planes(1.0, 0, 0.2)
    assert phase.miller_indices is old[0]
    assert phase.structure_factors is old[1]


def test_disabling_cif_clears_factors_even_with_equal_counts():
    phase = Phase(CELL, "P3221", QUARTZ)
    phase._setup_diffracting_planes(1.0, 0, 0.4)
    assert phase.structure_factors.shape == (len(phase.miller_indices), 2)
    phase.path_to_cif_file = None
    phase._setup_diffracting_planes(1.0, 0, 0.4)
    assert phase.structure_factors is None
    phase._setup_diffracting_planes(1.0, 0, 0.001)
    assert phase.miller_indices.shape == (0, 3)


@pytest.mark.parametrize("wavelength", [0.0, -0.7, np.nan, np.inf])
def test_invalid_wavelength_cannot_select_a_reflection_range(wavelength):
    with pytest.raises(ValueError, match="wavelength"):
        Phase(CELL, "P3221")._setup_diffracting_planes(wavelength, 0, 0.4)


@pytest.fixture
def mixed(tmp_path):
    path = tmp_path / "adp.cif"
    path.write_text("""data_mixed
_cell_length_a 4.926
_cell_length_b 4.926
_cell_length_c 5.4189
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 120
_symmetry_space_group_name_H-M 'P 32 2 1'
loop_
_atom_type_symbol
_atom_type_scat_dispersion_real
_atom_type_scat_dispersion_imag
Si 0.06 0.04
O -0.07 0.02
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_symmetry_multiplicity
_atom_site_occupancy
_atom_site_adp_type
_atom_site_U_iso_or_equiv
Si1 Si 0.47 0.00 0.00 3 0.8 Uiso 0.014
O1 O 0.4 0.29 0.1 6 1 Uani .
loop_
_atom_site_aniso_label
_atom_site_aniso_U_11
_atom_site_aniso_U_22
_atom_site_aniso_U_33
_atom_site_aniso_U_12
_atom_site_aniso_U_13
_atom_site_aniso_U_23
O1 0.017 0.013 0.012 0.008 -0.003 -0.004
""", encoding="ascii")
    return str(path)


def _complex_sum(path, h):
    # Evaluate each site in its own coordinate system using h @ R.
    builder = structure.build_atomlist()
    builder.CIFread(ciffile=None, cifblkname=None, cifblk=utils._cif_open(path))
    sym = sg.sg(sgname="P3221")
    stl = tools.sintl(CELL, h)
    total = 0j
    for atom in builder.atomlist.atom:
        fp, fpp = builder.atomlist.dispersion[atom.atomtype]
        f = structure.FormFactor(atom.atomtype, stl) + complex(fp, fpp)
        for rotation, shift in zip(sym.rot, sym.trans):
            q = h @ rotation
            if atom.adp_type == "Uani":
                beta = structure.Uij2betaij(atom.adp, CELL)
                dw = np.exp(-q @ beta @ q)
            else:
                dw = np.exp(-8 * np.pi**2 * atom.adp * stl**2)
            phase = np.exp(2j * np.pi * (q @ atom.pos + h @ shift))
            total += atom.occ * atom.symmulti / sym.nsymop * f * dw * phase
    return [total.real, total.imag]


@pytest.mark.parametrize("device", DEVICES)
def test_mixed_displacements_preserve_hkl_rows_and_complex_phase(mixed, device, monkeypatch):
    hkl = np.array([[2, 1, 1], [-2, -1, -1], [0, 0, 4], [3, -2, 0], [2, 1, 1]])
    ref = [_complex_sum(mixed, h) for h in hkl]
    calc = factors.compute_structure_factors_batch
    actual = calc(hkl, CELL, "P3221", mixed, device)
    assert actual.dtype == np.float64
    np.testing.assert_allclose(actual, ref, rtol=2e-12, atol=2e-12)
    monkeypatch.setattr(utils, "return_device_memory", lambda d: {"available_gb": 8, "free_gb": 0})
    assert factors._block_length(torch.device(device), 2, 6) == 1
    np.testing.assert_allclose(calc(hkl, CELL, "P3221", mixed, device), ref, rtol=2e-12, atol=2e-12)
    assert calc(hkl[:0], CELL, "P3221", mixed, device).shape == (0, 2)


@pytest.mark.parametrize("hkl", [[[0, np.nan, 2]], [[0, 0.5, 1]], [[1, 0]]])
def test_reject_invalid_indices(hkl):
    with pytest.raises(ValueError, match="Miller"):
        factors.compute_structure_factors_batch(np.asarray(hkl), CELL, "P3221", QUARTZ)


@pytest.mark.parametrize("device", DEVICES)
def test_oom_retries_the_same_reflections_and_propagates_at_minimum(device, monkeypatch):
    # Simulate an allocator losing headroom after the initial capacity check.
    hkl = np.array([[2, 1, 1], [0, 0, 3], [-1, -2, -2], [2, 1, 1], [3, 1, 2]])[::-1]
    calc = factors.compute_structure_factors_batch
    expected = calc(hkl, CELL, "P3221", QUARTZ, device)
    evaluate = factors._Sites.evaluate
    sizes = []

    def limited(self, rows):
        sizes.append(len(rows))
        if len(rows) > 2:
            raise torch.cuda.OutOfMemoryError("simulated")
        return evaluate(self, rows)

    monkeypatch.setattr(factors, "_block_length", lambda *_: 5)
    monkeypatch.setattr(factors._Sites, "evaluate", limited)
    if device == "cuda":
        actual = calc(hkl, CELL, "P3221", QUARTZ, device)
        np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=2e-12)
        assert sizes == [5, 2, 2, 1]
    else:
        with pytest.raises(torch.cuda.OutOfMemoryError, match="simulated"):
            calc(hkl, CELL, "P3221", QUARTZ, device)
        assert sizes == [5]

    def starved(self, rows):
        raise torch.cuda.OutOfMemoryError("exhausted")

    monkeypatch.setattr(factors._Sites, "evaluate", starved)
    with pytest.raises(torch.cuda.OutOfMemoryError, match="exhausted"):
        calc(hkl[:1], CELL, "P3221", QUARTZ, device)


def test_invalid_factors_cannot_replace_a_usable_snapshot(monkeypatch):
    phase = Phase(CELL, "P3221", QUARTZ)
    phase._setup_diffracting_planes(1.0, 0, 0.4)
    old = phase.miller_indices, phase.structure_factors
    for bad in (np.zeros((3, 1)), np.full((len(old[0]), 2), np.nan)):
        monkeypatch.setattr(factors, "compute_structure_factors_batch", lambda *_: bad)
        with pytest.raises(ValueError, match="factor"):
            phase._setup_diffracting_planes(1.0, 0, 0.4)
        assert phase.miller_indices is old[0] and phase.structure_factors is old[1]


def test_cif_reuse_checks_bytes_and_does_not_store_results(mixed, monkeypatch):
    path = Path(mixed)
    rows = np.array([[1, 0, 1], [1, 2, 0]])
    read = utils._cif_open
    calls = []

    def counted(stream):
        calls.append(1)
        return read(stream)

    def solve():
        return factors.compute_structure_factors_batch(rows, CELL, "P3221", path, "cpu")

    monkeypatch.setattr(utils, "_cif_open", counted)
    stamp = path.stat()
    original = solve()
    expected = original.copy()
    original.fill(0)
    np.testing.assert_array_equal(solve(), expected)
    assert len(calls) == 1

    content = path.read_bytes()
    path.write_bytes(content.replace(b"0.47 ", b"0.45 "))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert path.stat().st_size == stamp.st_size
    updated = solve()
    assert len(calls) == 2
    assert not np.allclose(updated, expected)
    np.testing.assert_allclose(updated, [_complex_sum(mixed, h) for h in rows], rtol=2e-12, atol=2e-12)


def test_large_cif_and_stream_produce_the_same_factors(mixed):
    from io import BytesIO

    path = Path(mixed)
    raw = path.read_bytes()
    h = np.array([[2, 1, -1], [-1, 2, 0]])
    calc = factors.compute_structure_factors_batch
    expected = calc(h, CELL, "P3221", BytesIO(raw), "cpu")
    path.write_bytes(raw + b"\n" + b"# Padding\n" * 15000)
    h.setflags(write=False)
    np.testing.assert_array_equal(calc(h, CELL, "P3221", path, "cpu"), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_tensor_indices_match_readonly_arrays(device):
    h = np.array([[1, 2, 0], [2, 0, -1]])
    values = torch.as_tensor(h, device=device)
    calc = factors.compute_structure_factors_batch
    expected = calc(h, CELL, "P3221", QUARTZ, device)
    np.testing.assert_allclose(calc(values, CELL, "P3221", QUARTZ, device), expected, atol=2e-12, rtol=2e-12)
    with pytest.raises(ValueError, match="Miller"):
        calc(values.bool(), CELL, "P3221", QUARTZ, device)
