"""Electron-ion (E_en) electrostatic energy for the QE/ONCVPSP pseudopotential pipeline,
complementing E_ee = 0.5 c^T S c (Coulomb-metric RI fit, from `salted.qe.density_fitting`'s saved
coefficients/overlaps) and QE's own reported E_nn ("ewald contribution").

=== Why this is needed ===

QE's ONCVPSP pseudopotentials have no GTH-style analytic "ion = smeared Gaussian charge"
representation, so `salted.cp2k.utils.compute_hartree_energy`'s E_en/E_nn machinery (which relies
on that GTH-specific form) cannot be reused directly for QE.

=== Method -- ported directly from QE's own PW/src/vloc_of_g.f90 ===

An earlier approach built E_en from an arbitrary, user-tunable Gaussian-smearing split (long-range
via FFT + short-range correction via a real-space grid sum). That was found to be WRONG: the total
was not independent of the smearing width as it mathematically must be (it drifted monotonically
and never plateaued).

Reading QE's actual source (PW/src/vloc_of_g.f90) showed why: QE does the same long-range/
short-range erf-split trick, but (a) with a FIXED splitting width (erf(r), i.e. sigma = 1/sqrt(2)
bohr -- never tuned), and (b) critically, it integrates the short-range part by 1D radial
quadrature (Simpson's rule) on the pseudopotential's OWN fine radial mesh, never on the coarse 3D
real-space density/FFT grid. That mismatch -- trying to resolve a function with curvature on the
~0.01-0.1 bohr scale using a ~0.2 bohr grid -- was the actual bug.

This module ports vloc_of_g.f90's G != 0 branch verbatim (`compute_vloc_of_g`): for each species,
build the per-atom reciprocal-space local-potential form factor vloc_spe(G) via Simpson quadrature
on the UPF's own radial mesh, then combine with the structure factor and the fitted density's own
FFT to get:

    E_en = -2 * sum_{G in half-sphere, G != 0} Re[ conj(rho_fit(G)) * V_ion(G) ]
    V_ion(G) = sum_species vloc_spe(G) * S_spe(G),   S_spe(G) = sum_{atoms of spe} exp(-iG.R_atom)

(vloc_spe(G) already carries QE's own 4*pi/Omega normalization, so no extra volume factor is
needed here.) This has no free numerical parameter left to tune, and no real-space grid is used
anywhere in evaluating the ion potential.

=== Caveats -- read before trusting these numbers ===

  - G = 0 is dropped (same convention used for E_ee/E_nn throughout this pipeline). QE's own G=0
    "alpha Z" term, combined with the corresponding G=0 terms of E_ee (Hartree) and E_nn (Ewald),
    cancels exactly for a neutral cell -- dropping all three consistently is equivalent.
  - This captures ONLY the LOCAL part of the pseudopotential-electron interaction. QE's actual
    pseudopotentials also have a NONLOCAL (Kleinman-Bylander projector) contribution to the
    electron-ion energy that has no density-only representation and is NOT included here -- same
    scope limitation `compute_hartree_energy` already has for GTH's own nonlocal projectors.
  - There is no QE-reported quantity to directly validate E_en against: QE's own total-energy
    decomposition (PW/src/electrons.f90) never isolates it -- "eband + deband" lumps kinetic +
    nonlocal + local-pseudopotential together. Only E_ee (QE's "hartree contribution") and E_nn
    (QE's "ewald contribution") are isolated and independently checkable. Treat E_en here as
    internally self-consistent (fixed-point formula, converged radial quadrature) but not
    externally benchmarked.

NOTE: with the coulomb metric, `salted.qe.density_fitting` now reports E_ee/E_en/E_nn for every
configuration automatically (reusing `compute_vloc_of_g`/`parse_upf_local` from here, but projecting
V_ion onto the basis analytically instead of reading a reconstructed cube). This standalone script
remains useful for re-evaluating saved fits and for `--check-convergence`.

Requires `salted.qe.density_fitting` (coefficients/overlaps) and `salted.qe.df2cube`
(reconstructed cubes) to already have been run; `--compare-true-density` additionally requires
`salted.qe.qe2cube`'s true-density cube and `salted.qe.run_qe`'s `espresso.pwo`.

Usage:
    python3 -m salted.qe.electrostatic_energy -i 0-4 --compare-true-density
"""

import argparse
import os.path as osp
import re

import numpy as np
from scipy.integrate import simpson
from scipy.special import erf
from ase.io import read as ase_read

from salted.constants import bohr2angs
from salted.cp2k.utils import get_reciprocal_grid, get_w_prim
from salted.qe.df2cube import RECONSTRUCTED_CUBE_SUFFIX
from salted.qe.qe2cube import CUBE_FNAME
from salted.qe.xyz2sys import STRUCTURE_FNAME
from salted.sys_utils import ARGHELP_INDEX_STR, ParseConfig, load_overlap, parse_index_str

ESPRESSO_PWO_FNAME = "espresso.pwo"

HARTREE_RE = re.compile(r"hartree contribution\s*=\s*([\-\d.]+)\s*Ry")
EWALD_RE = re.compile(r"ewald contribution\s*=\s*([\-\d.]+)\s*Ry")
UPF_Z_VALENCE_RE = re.compile(r'z_valence\s*=\s*"\s*([\-\d.]+)\s*"', re.IGNORECASE)

RY_TO_HA = 0.5


def parse_upf_local(upf_path: str):
    """Return (r_mesh [bohr], v_loc_ry [Rydberg, QE's own tabulation units], z_valence) from a
    UPF pseudopotential file. Kept in Rydberg units (not converted) so `compute_vloc_of_g` can
    port QE's own formula verbatim."""
    with open(upf_path) as f:
        text = f.read()

    m = UPF_Z_VALENCE_RE.search(text)
    if m is None:
        raise ValueError(f"Could not find z_valence in {upf_path}")
    z_valence = float(m.group(1))

    r_block = re.search(r"<PP_R [^>]*>(.*?)</PP_R>", text, re.S)
    v_block = re.search(r"<PP_LOCAL [^>]*>(.*?)</PP_LOCAL>", text, re.S)
    if r_block is None or v_block is None:
        raise ValueError(f"Could not find PP_R/PP_LOCAL block in {upf_path}")

    r_mesh = np.fromstring(r_block.group(1), sep=" ")
    v_loc_ry = np.fromstring(v_block.group(1), sep=" ")
    if len(r_mesh) != len(v_loc_ry):
        raise ValueError(f"{upf_path}: PP_R / PP_LOCAL size mismatch ({len(r_mesh)} vs {len(v_loc_ry)})")

    return r_mesh, v_loc_ry, z_valence


def compute_vloc_of_g(r_mesh, v_loc_ry, z_valence, g_array, omega, batch_size=3000):
    """Port of QE's PW/src/vloc_of_g.f90, G != 0 branch (the "normal case", no ESM/2D-cutoff).
    Returns vloc(G) in Hartree for each |G| in g_array (bohr^-1, must all be > 0).

    QE (Rydberg atomic units, e2 = 2):
        aux1(r)   = r*V_loc(r) + Z*e2*erf(r)
        vloc(G)   = (4*pi/Omega) * [ Simpson_r( aux1(r) * sin(G r)/G )  -  Z*e2*exp(-G^2/4)/G^2 ]
    (the erf(r) subtraction/re-addition uses a FIXED width, equivalent to sigma = 1/sqrt(2) bohr
    -- not a tunable parameter.)
    """
    e2 = 2.0
    aux1 = r_mesh * v_loc_ry + z_valence * e2 * erf(r_mesh)

    g_array = np.asarray(g_array, dtype=float)
    vloc = np.empty_like(g_array)
    for start in range(0, len(g_array), batch_size):
        g_batch = g_array[start:start + batch_size]
        integrand = aux1[None, :] * np.sin(g_batch[:, None] * r_mesh[None, :]) / g_batch[:, None]
        vlcp = simpson(integrand, x=r_mesh, axis=1)
        vlcp -= z_valence * e2 * np.exp(-g_batch**2 * 0.25) / g_batch**2
        vloc[start:start + batch_size] = vlcp

    vloc *= 4.0 * np.pi / omega
    return vloc * RY_TO_HA


def ion_local_potential_rec(
    upf_local: dict,
    atomic_symbols,
    atomic_coords,
    Gvec_half,
    knorm_vec,
    volume,
    mesh_decimation: int = 1,
) -> np.ndarray:
    """Return the summed local ionic potential on the fit's reciprocal grid."""
    knorm_unique, inverse = np.unique(np.round(knorm_vec, 10), return_inverse=True)
    v_ion_rec = np.zeros(len(Gvec_half), dtype=np.complex128)
    for spe in sorted(set(atomic_symbols)):
        r_mesh, v_loc_ry, z_valence = upf_local[spe]
        r_mesh = r_mesh[::mesh_decimation]
        v_loc_ry = v_loc_ry[::mesh_decimation]
        vloc_g = compute_vloc_of_g(
            r_mesh, v_loc_ry, z_valence, knorm_unique, volume
        )[inverse]
        structure_factor = np.zeros(len(Gvec_half), dtype=np.complex128)
        for atom_idx, atom_spe in enumerate(atomic_symbols):
            if atom_spe == spe:
                structure_factor += np.exp(
                    -1j * (Gvec_half @ atomic_coords[atom_idx])
                )
        v_ion_rec += vloc_g * structure_factor
    return v_ion_rec


def read_qe_energies(conf_dir: str) -> tuple[float | None, float | None]:
    """Read QE's ionic Ewald and Hartree contributions, returned in Hartree."""
    output_path = osp.join(conf_dir, ESPRESSO_PWO_FNAME)
    if not osp.exists(output_path):
        return None, None
    with open(output_path) as handle:
        text = handle.read()
    ewald_match = EWALD_RE.search(text)
    hartree_match = HARTREE_RE.search(text)
    e_nn = float(ewald_match.group(1)) * RY_TO_HA if ewald_match else None
    e_hartree = (
        float(hartree_match.group(1)) * RY_TO_HA if hartree_match else None
    )
    return e_nn, e_hartree


def fit_electrostatic_energies(ctx, fit, geom_idx: int, upf_local: dict) -> dict:
    """Compute QE electrostatic energies from an in-memory shared fit result.

    This is the refactored equivalent of the original QE fitter's integrated
    diagnostic. It reuses the shared fit's reciprocal grid, basis transforms,
    contraction matrix, target-density transform, coefficients and overlap.
    """
    atomic_symbols = ctx.atomic_symbols[geom_idx]
    atomic_coords = ctx.atomic_coords[geom_idx]
    natoms = int(ctx.natoms[geom_idx])
    conf_dir = osp.join(ctx.inp.qm.path2qm, f"conf_{geom_idx + 1}")

    v_ion_rec = ion_local_potential_rec(
        upf_local,
        atomic_symbols,
        atomic_coords,
        fit.Gvec_half,
        fit.knorm_vec,
        fit.volume,
    )
    rho_v_rec = fit.knorm_vec**2 * fit.volume * v_ion_rec / (4.0 * np.pi)
    wp_v = get_w_prim(
        fit.Gvec_half,
        natoms,
        atomic_coords,
        ctx.npgf,
        ctx.lmax_numba,
        atomic_symbols,
        fit.pwc_prim_re,
        fit.pwc_prim_im,
        fit.volume,
        rho_v_rec,
        "coulomb",
        fit.gcuts,
    )

    e_en = float(fit.coefficients @ (fit.contraction.T @ wp_v))
    e_ee = 0.5 * float(
        fit.coefficients @ (fit.overlap @ fit.coefficients)
    )
    e_en_true = 2.0 * float(
        np.sum((np.conj(fit.rho_ks_rec) * v_ion_rec).real)
    )
    e_nn, e_hartree_qe = read_qe_energies(conf_dir)

    result = {
        "e_ee": e_ee,
        "e_en": e_en,
        "e_nn": e_nn,
        "e_en_true": e_en_true,
        "e_hartree_qe": e_hartree_qe,
        "e_total": None,
        "e_total_true": None,
    }
    if e_nn is not None:
        result["e_total"] = e_ee + e_en + e_nn
        if e_hartree_qe is not None:
            result["e_total_true"] = e_hartree_qe + e_en_true + e_nn
    return result


def format_electrostatics(conf_n: int, energies: dict, verbose: bool) -> str:
    """Format the per-configuration diagnostic emitted during density fitting."""

    def fmt(value):
        return f"{value:.8f}" if value is not None else "n/a"

    lines = [
        f"conf {conf_n}: electrostatic energy E_ee+E_en+E_nn = "
        f"{fmt(energies['e_total'])} Ha (E_ee = {fmt(energies['e_ee'])}, "
        f"E_en = {fmt(energies['e_en'])}, E_nn = {fmt(energies['e_nn'])} Ha)"
    ]
    if energies["e_nn"] is None:
        lines.append(
            f"conf {conf_n}:   no QE ewald contribution found in "
            f"{ESPRESSO_PWO_FNAME}; total not available"
        )
    if verbose:
        lines.append(
            f"conf {conf_n}:   true QE density: E_en = "
            f"{fmt(energies['e_en_true'])} Ha (fit - true: "
            f"{energies['e_en'] - energies['e_en_true']:+.6f}), "
            f"E_ee(QE hartree) = {fmt(energies['e_hartree_qe'])} Ha, "
            f"total = {fmt(energies['e_total_true'])} Ha"
        )
        if energies["e_total"] is not None and energies["e_total_true"] is not None:
            lines[-1] += (
                f" (fit - true: "
                f"{energies['e_total'] - energies['e_total_true']:+.6f})"
            )
    return "\n".join(lines)


def _read_cube(cube_path: str, natoms: int):
    """Same raw cube parsing as `salted.qe.df2cube`/`salted.qe.density_fitting`, taking an
    explicit path (both the fitted-density and true-density cubes are read through this)."""
    with open(cube_path) as cubefile:
        lines = cubefile.readlines()
    nside = [int(lines[3].split()[0]), int(lines[4].split()[0]), int(lines[5].split()[0])]
    npoints = nside[0] * nside[1] * nside[2]
    dx, dy, dz = float(lines[3].split()[1]), float(lines[4].split()[2]), float(lines[5].split()[3])
    origin = np.asarray(lines[2].split(), dtype=float)[1:4]
    rho = np.fromstring("".join(lines[6 + natoms:]), dtype=np.float64, sep=" ")
    if rho.size != npoints:
        raise ValueError(f"{cube_path}: inconsistent number of grid points ({rho.size} != {npoints})")
    return rho, nside, (dx, dy, dz), origin


def get_half_sphere_g(nx, ny, nz, dx, dy, dz):
    """Half-sphere G != 0 set + matching rho_fit(G) extraction mask, consistent with the
    G=0-dropping convention used for E_ee/E_nn elsewhere in this pipeline (same mask as
    `salted.qe.density_fitting.fit_one`'s coulomb-metric branch)."""
    Gvec = get_reciprocal_grid(nx, ny, nz, dx, dy, dz)
    mask = (
        (Gvec[:, 2] > 0) |
        ((Gvec[:, 2] == 0) & (Gvec[:, 1] > 0)) |
        ((Gvec[:, 2] == 0) & (Gvec[:, 1] == 0) & (Gvec[:, 0] >= 0)))
    Gvec_half = Gvec[mask][1:]
    knorm_vec = np.linalg.norm(Gvec_half, axis=1)
    return Gvec_half, knorm_vec, mask


def compute_e_en(rho_grid, nside, d, atomic_symbols, rel_coords, upf_data, mesh_decimation=1):
    """E_en = -<rho_fit | V_ion>, V_ion built exactly as QE builds its own local pseudopotential
    in reciprocal space (see compute_vloc_of_g). `mesh_decimation` keeps every Nth point of each
    species' UPF radial mesh -- used only by --check-convergence to test radial-quadrature
    convergence (N=1 is the full, intended resolution)."""
    nx, ny, nz = nside
    dx, dy, dz = d
    volume = (nx * dx) * (ny * dy) * (nz * dz)

    rho_grid_3d = rho_grid.reshape((nx, ny, nz))
    rho_fit_rec_full = np.fft.fftn(rho_grid_3d).ravel() * dx * dy * dz

    Gvec_half, knorm_vec, mask = get_half_sphere_g(nx, ny, nz, dx, dy, dz)
    rho_fit_rec = rho_fit_rec_full[mask][1:]

    v_ion_rec = ion_local_potential_rec(
        upf_data,
        atomic_symbols,
        rel_coords,
        Gvec_half,
        knorm_vec,
        volume,
        mesh_decimation,
    )

    # No extra sign flip: V_loc(r) in the UPF already is the (negative, attractive) potential
    # energy felt by an electron near the ion, so E_en = <rho_fit | V_ion> directly (rho_fit is a
    # positive electron-number density).
    e_en = 2.0 * float(np.sum((np.conj(rho_fit_rec) * v_ion_rec).real))
    return e_en


def energy_for_one(inp, geom_idx: int, upf_data: dict, check_convergence: bool, compare_true_density: bool) -> dict:
    """Compute E_ee/E_en/E_nn (and, optionally, the same against QE's own true SCF density) for
    one configuration. Returns a dict of the reported quantities (all energies in Hartree)."""
    conf_n = geom_idx + 1
    conf_dir = osp.join(inp.qm.path2qm, f"conf_{conf_n}")

    atoms = ase_read(osp.join(conf_dir, STRUCTURE_FNAME))
    atomic_symbols = atoms.get_chemical_symbols()
    coords = atoms.get_positions() / bohr2angs
    natoms = len(atomic_symbols)

    cube_path = osp.join(inp.salted.saltedpath, "cubes", f"conf_{conf_n}{RECONSTRUCTED_CUBE_SUFFIX}")
    rho_grid, nside, d, origin = _read_cube(cube_path, natoms)
    rel_coords = coords - origin

    c = np.load(osp.join(inp.salted.saltedpath, "coefficients", f"coefficients_conf{geom_idx}.npy"))
    S = load_overlap(
        osp.join(inp.salted.saltedpath, "overlaps", f"overlap_conf{geom_idx}.npy")
    )
    e_ee = 0.5 * float(c @ (S @ c))

    with open(osp.join(conf_dir, ESPRESSO_PWO_FNAME)) as f:
        text = f.read()
    e_nn = float(EWALD_RE.search(text).group(1)) / 2.0
    e_hartree_qe_ha = float(HARTREE_RE.search(text).group(1)) / 2.0

    e_en = compute_e_en(rho_grid, nside, d, atomic_symbols, rel_coords, upf_data)
    e_total = e_ee + e_en + e_nn

    result = {"conf_n": conf_n, "e_ee": e_ee, "e_en": e_en, "e_nn": e_nn, "e_total": e_total}

    if check_convergence:
        result["e_en_2x"] = compute_e_en(rho_grid, nside, d, atomic_symbols, rel_coords, upf_data, mesh_decimation=2)
        result["e_en_4x"] = compute_e_en(rho_grid, nside, d, atomic_symbols, rel_coords, upf_data, mesh_decimation=4)

    if compare_true_density:
        true_cube_path = osp.join(conf_dir, CUBE_FNAME)
        rho_true, nside_t, d_t, origin_t = _read_cube(true_cube_path, natoms)
        rel_coords_t = coords - origin_t
        e_en_true = compute_e_en(rho_true, nside_t, d_t, atomic_symbols, rel_coords_t, upf_data)
        e_total_true = e_hartree_qe_ha + e_en_true + e_nn
        result["e_en_true"] = e_en_true
        result["e_total_true"] = e_total_true

    return result


def main(geom_indexes: list[int] | None, check_convergence: bool = False, compare_true_density: bool = False):
    inp = ParseConfig().parse_input()
    assert inp.qm.qmcode.lower() == "qe", f"{inp.qm.qmcode=}, but expected 'qe'"
    assert inp.qm.dfmetric == "coulomb", f"{inp.qm.dfmetric=}, but E_ee=0.5*c^T*S*c assumes the coulomb metric"

    ndata = len(ase_read(inp.system.filename, ":"))
    if geom_indexes is None:
        geom_indexes = list(range(ndata))
    else:
        geom_indexes = [i for i in geom_indexes if i < ndata]

    pseudo_map = inp.qm.pseudopotentials.to_dict()
    upf_data = {spe: parse_upf_local(osp.join(inp.qm.pseudo_dir, fname)) for spe, fname in pseudo_map.items()}
    print(f"Z_valence: {{{', '.join(f'{spe!r}: {d[2]}' for spe, d in upf_data.items())}}}")

    rows = []
    for geom_idx in geom_indexes:
        try:
            r = energy_for_one(inp, geom_idx, upf_data, check_convergence, compare_true_density)
        except Exception as exc:
            print(f"conf {geom_idx + 1}: FAILED: {exc}", flush=True)
            continue

        print(f"\nconf {r['conf_n']}:")
        print(f"  E_ee           = {r['e_ee']:12.6f} Ha")
        print(f"  E_en           = {r['e_en']:12.6f} Ha")
        print(f"  E_nn           = {r['e_nn']:12.6f} Ha  (QE ewald contribution, exact)")
        print(f"  E_ee+E_en+E_nn = {r['e_total']:12.6f} Ha")

        if check_convergence:
            print(f"  convergence: E_en @ full UPF mesh: {r['e_en']:.8f}, "
                  f"@ 2x-decimated mesh: {r['e_en_2x']:.8f}, @ 4x-decimated mesh: {r['e_en_4x']:.8f}")

        if compare_true_density:
            print(f"  --- true QE density (pre-RI-projection, {CUBE_FNAME}) ---")
            print(f"  E_en(true)     = {r['e_en_true']:12.6f} Ha  (diff from fit: {r['e_en'] - r['e_en_true']:+.6f} Ha)")
            print(f"  E_total(true)  = {r['e_total_true']:12.6f} Ha  (diff from fit: {r['e_total'] - r['e_total_true']:+.6f} Ha)")

        rows.append(r)

    print("\n=== summary ===")
    if compare_true_density:
        print(f"{'conf':>5} {'E_ee':>12} {'E_en':>12} {'E_nn':>12} {'E_total':>12} "
              f"{'E_en(true)':>12} {'E_total(true)':>14} {'dE_total':>10}")
        for r in rows:
            print(f"{r['conf_n']:>5} {r['e_ee']:12.6f} {r['e_en']:12.6f} {r['e_nn']:12.6f} {r['e_total']:12.6f} "
                  f"{r['e_en_true']:12.6f} {r['e_total_true']:14.6f} {r['e_total'] - r['e_total_true']:+10.6f}")
        if rows:
            diffs = np.array([r["e_total"] - r["e_total_true"] for r in rows])
            print(f"\nE_total(fit) - E_total(true): mean = {diffs.mean():+.6f} Ha, "
                  f"stdev = {diffs.std():.6f} Ha, max|diff| = {np.max(np.abs(diffs)):.6f} Ha")
    else:
        print(f"{'conf':>5} {'E_ee':>12} {'E_en':>12} {'E_nn':>12} {'E_total':>12}")
        for r in rows:
            print(f"{r['conf_n']:>5} {r['e_ee']:12.6f} {r['e_en']:12.6f} {r['e_nn']:12.6f} {r['e_total']:12.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--idx", type=str, default="all", help=ARGHELP_INDEX_STR)
    parser.add_argument("--check-convergence", action="store_true",
                         help="also report E_en with the UPF radial mesh decimated 2x and 4x, to check radial-quadrature convergence")
    parser.add_argument("--compare-true-density", action="store_true",
                         help="also compute E_en (and E_ee+E_en+E_nn) from QE's own true SCF density "
                              f"(conf_N/{CUBE_FNAME}, the RI-fit's target, before any projection onto the RI basis) "
                              "and report the fit-vs-true difference")
    args = parser.parse_args()

    main(parse_index_str(args.idx), check_convergence=args.check_convergence, compare_true_density=args.compare_true_density)
