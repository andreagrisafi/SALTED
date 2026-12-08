"""Tests for QE electrostatic energies integrated with the shared fitter."""

from types import SimpleNamespace

import numpy as np

from salted.qe import electrostatic_energy


def test_fit_energies_reuse_shared_fit_intermediates(tmp_path, monkeypatch):
    conf_dir = tmp_path / "conf_1"
    conf_dir.mkdir()
    (conf_dir / electrostatic_energy.ESPRESSO_PWO_FNAME).write_text(
        "hartree contribution = 10.0 Ry\n"
        "ewald contribution = 6.0 Ry\n"
    )

    ctx = SimpleNamespace(
        inp=SimpleNamespace(qm=SimpleNamespace(path2qm=str(tmp_path))),
        atomic_symbols=[["H"]],
        atomic_coords=[np.zeros((1, 3))],
        natoms=np.array([1]),
        npgf=object(),
        lmax_numba=object(),
    )
    fit = SimpleNamespace(
        Gvec_half=np.array([[1.0, 0.0, 0.0]]),
        knorm_vec=np.array([1.0]),
        volume=2.0,
        pwc_prim_re=object(),
        pwc_prim_im=object(),
        gcuts=object(),
        contraction=np.array([[3.0]]),
        coefficients=np.array([2.0]),
        overlap=np.array([[4.0]]),
        rho_ks_rec=np.array([5.0 + 0.0j]),
    )

    monkeypatch.setattr(
        electrostatic_energy,
        "ion_local_potential_rec",
        lambda *args: np.array([7.0 + 0.0j]),
    )
    projected_densities = []

    def fake_get_w_prim(*args):
        projected_densities.append(args[9])
        return np.array([11.0])

    monkeypatch.setattr(electrostatic_energy, "get_w_prim", fake_get_w_prim)

    energies = electrostatic_energy.fit_electrostatic_energies(
        ctx, fit, 0, {"H": object()}
    )

    np.testing.assert_allclose(
        projected_densities[0], np.array([7.0 / (2.0 * np.pi)])
    )
    assert energies == {
        "e_ee": 8.0,
        "e_en": 66.0,
        "e_nn": 3.0,
        "e_en_true": 70.0,
        "e_hartree_qe": 5.0,
        "e_total": 77.0,
        "e_total_true": 78.0,
    }


def test_missing_qe_output_keeps_partial_energy_report(tmp_path):
    energies = {
        "e_ee": 1.0,
        "e_en": -2.0,
        "e_nn": None,
        "e_en_true": -2.5,
        "e_hartree_qe": None,
        "e_total": None,
        "e_total_true": None,
    }

    text = electrostatic_energy.format_electrostatics(4, energies, verbose=False)

    assert "E_ee+E_en+E_nn = n/a Ha" in text
    assert "no QE ewald contribution found" in text
