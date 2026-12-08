from __future__ import annotations

import glob
import os
import os.path as osp
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from ase.io.cube import read_cube as ase_read_cube
from ase.units import Bohr as ase_bohr

from salted.constants import bohr2angs
from salted.cp2k.utils import (
    build_contraction_matrix,
    build_gcutoff,
    build_gvec,
    compute_hartree_energy,
    get_basis_set_info_numba,
    get_rho_n,
    get_w_prim,
    gto_rec,
    gto_rec_ewald,
    gto_rec_g0,
    gto_rec_prim,
    overlap_coulomb_real,
    overlap_coulomb_rec,
    overlap_identity,
    pair_cutoffs,
    read_local_pseudo,
    setup_pyscf_ewald,
    setup_pyscf_species,
)
from salted.sys_utils import (
    ParseConfig,
    check_MPI_tasks_count,
    detect_mpi,
    distribute_jobs,
    read_system,
    save_overlap,
)


@dataclass
class FitContext:
    """Configuration-independent data for a set of density fits."""

    inp: object
    species: list[str]
    lmax: dict
    nmax: dict
    lmax_max: int
    atomic_symbols: list[list[str]]
    atomic_coords: list[np.ndarray]
    natoms: np.ndarray
    lmax_numba: object
    nmax_numba: object
    npgf: object
    nbasis: object
    alphas: object
    contranorm: object
    pseudocharge: dict[str, float]
    pyscf_data: object
    pyscf_ewald: object | None
    rcut_pairs: dict
    sigma_ewald: float | None


@dataclass
class FitResult:
    """Fit outputs plus intermediates used by CP2K's Hartree diagnostic."""

    coefficients: np.ndarray
    overlap: np.ndarray
    nside: tuple[int, int, int]
    dr: np.ndarray
    origin: np.ndarray
    volume: float
    gidx: np.ndarray
    Gvec_half: np.ndarray
    knorm_vec: np.ndarray
    rho_ks_rec: np.ndarray
    pwc_prim_re: object
    pwc_prim_im: object
    contraction: np.ndarray
    gcuts: object


def read_density_cube(
    path: str,
) -> tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]:
    """Read cube density with ASE and return grid quantities in atomic units.

    SALTED's reciprocal-grid implementation currently assumes orthogonal grid
    vectors.  Rejecting skewed grids here avoids silently discarding off-diagonal
    cube-vector components.
    """
    with open(path) as handle:
        cube = ase_read_cube(handle, read_data=True)
    density = np.asarray(cube["data"], dtype=np.float64)
    # ASE's cube reader converts the header from Bohr with ase.units.Bohr.
    # Invert that conversion with the same constant: SALTED's bohr2angs differs
    # in the tenth decimal place, and using it here perturbs the cell volume and
    # therefore every fitted coefficient.
    spacing = np.asarray(cube["spacing"], dtype=float) / ase_bohr
    off_diagonal = spacing - np.diag(np.diag(spacing))
    if not np.allclose(off_diagonal, 0.0, atol=1.0e-12):
        raise ValueError(
            f"{path}: SALTED density fitting requires an orthogonal cube grid"
        )
    dr = np.diag(spacing)
    if np.any(dr <= 0.0):
        raise ValueError(f"{path}: cube grid spacings must be positive, got {dr}")
    origin = np.asarray(cube["origin"], dtype=float) / ase_bohr
    return density, tuple(int(n) for n in density.shape), dr, origin


def build_fit_context(inp, pseudocharge: dict[str, float]) -> FitContext:
    """Build all configuration-independent fitting data."""
    df_metric = inp.qm.dfmetric
    if df_metric not in ("identity", "coulomb"):
        raise ValueError(
            f"qm.dfmetric must be 'identity' or 'coulomb', got {df_metric!r}"
        )

    species, lmax, nmax, lmax_max, _, _, atomic_symbols, atomic_coords, natoms, _ = (
        read_system()
    )
    bdir = osp.join(inp.salted.saltedpath, "basis")
    lmax_numba, nmax_numba, npgf, nbasis, alphas, contranorm = get_basis_set_info_numba(
        lmax, nmax, species, inp.qm.dfbasis, bdir
    )
    pyscf_data = setup_pyscf_species(species, lmax, nmax_numba, alphas, contranorm)

    pyscf_ewald = None
    sigma_ewald = None
    if df_metric == "identity":
        rcut_pairs = pair_cutoffs(species, lmax, alphas)
    else:
        sigma_ewald = 2.0 / bohr2angs
        pyscf_ewald = setup_pyscf_ewald(
            species, lmax, nmax_numba, alphas, contranorm, sigma_ewald
        )
        rcut_pairs = {
            (spe1, spe2): 8.0 * sigma_ewald for spe1 in species for spe2 in species
        }

    return FitContext(
        inp=inp,
        species=species,
        lmax=lmax,
        nmax=nmax,
        lmax_max=lmax_max,
        atomic_symbols=atomic_symbols,
        atomic_coords=atomic_coords,
        natoms=natoms,
        lmax_numba=lmax_numba,
        nmax_numba=nmax_numba,
        npgf=npgf,
        nbasis=nbasis,
        alphas=alphas,
        contranorm=contranorm,
        pseudocharge=pseudocharge,
        pyscf_data=pyscf_data,
        pyscf_ewald=pyscf_ewald,
        rcut_pairs=rcut_pairs,
        sigma_ewald=sigma_ewald,
    )


def fit_one(
    ctx: FitContext,
    geom_idx: int,
    cube_path: str,
    rank: int = 0,
    singular_handler: Callable[[np.ndarray, int], None] | None = None,
) -> FitResult:
    """Project one cube density onto SALTED's auxiliary Gaussian basis."""
    inp = ctx.inp
    df_metric = inp.qm.dfmetric
    atomic_symbols = ctx.atomic_symbols[geom_idx]
    atomic_coords = ctx.atomic_coords[geom_idx]
    natoms = int(ctx.natoms[geom_idx])

    ntype = {spe: atomic_symbols.count(spe) for spe in ctx.species}
    n_elec = sum(ctx.pseudocharge[spe] * ntype[spe] for spe in ctx.species)
    ncoefs = sum(ctx.nbasis[spe] * ntype[spe] for spe in ctx.species)

    rho_ks, nside, dr, origin = read_density_cube(cube_path)
    volume = float(np.prod(np.asarray(nside) * dr))
    cell = np.diag(np.asarray(nside) * dr)

    Gvec_half, knorm_vec, gidx = build_gvec(nside, dr, df_metric)
    rho_ks_rec = np.fft.fftn(rho_ks).ravel()[gidx] * np.prod(dr)
    gcuts = build_gcutoff(ctx.alphas, ctx.species, ctx.lmax, knorm_vec)

    gmax_ewald_idx = None
    if df_metric == "coulomb":
        gmax_ewald = 2.0 * np.pi / ctx.sigma_ewald
        gmax_ewald_idx = np.searchsorted(knorm_vec, gmax_ewald).astype(np.int64)

    pwc_prim_re, pwc_prim_im = gto_rec_prim(
        ctx.lmax_numba, ctx.species, ctx.npgf, ctx.alphas, Gvec_half, gcuts
    )
    pwc_g0, pwc_spread = gto_rec_g0(
        natoms,
        atomic_symbols,
        ctx.lmax,
        ctx.nmax_numba,
        ctx.npgf,
        ctx.alphas,
        ctx.contranorm,
        ncoefs,
    )
    wp = get_w_prim(
        Gvec_half,
        natoms,
        atomic_coords,
        ctx.npgf,
        ctx.lmax_numba,
        atomic_symbols,
        pwc_prim_re,
        pwc_prim_im,
        volume,
        rho_ks_rec,
        df_metric,
        gcuts,
    )
    contraction = build_contraction_matrix(
        natoms,
        atomic_symbols,
        ctx.lmax,
        ctx.nmax_numba,
        ctx.npgf,
        ctx.contranorm,
    )
    w = contraction.T @ wp

    if df_metric == "identity":
        overlap = overlap_identity(
            cell,
            atomic_coords,
            atomic_symbols,
            ctx.nbasis,
            ncoefs,
            volume,
            ctx.pyscf_data,
            ctx.rcut_pairs,
        )
    else:
        overlap_sr = overlap_coulomb_real(
            cell,
            atomic_coords,
            atomic_symbols,
            ctx.nbasis,
            ncoefs,
            volume,
            ctx.pyscf_data,
            ctx.pyscf_ewald,
            pwc_g0,
            pwc_spread,
            ctx.sigma_ewald,
            ctx.rcut_pairs,
        )
        partial_wave_coefs = gto_rec(
            ctx.lmax_numba,
            ctx.nmax_numba,
            ctx.nbasis,
            ctx.species,
            ctx.npgf,
            ctx.contranorm,
            ctx.alphas,
            Gvec_half,
            gmax_ewald_idx,
        )
        partial_wave_coefs_ewald = gto_rec_ewald(
            ctx.lmax_numba,
            ctx.lmax_max,
            ctx.nmax_numba,
            ctx.nbasis,
            ctx.species,
            ctx.npgf,
            ctx.contranorm,
            ctx.alphas,
            Gvec_half,
            gmax_ewald_idx,
            ctx.sigma_ewald,
        )
        overlap_lr = overlap_coulomb_rec(
            Gvec_half,
            natoms,
            atomic_coords,
            ctx.nbasis,
            ncoefs,
            atomic_symbols,
            partial_wave_coefs,
            partial_wave_coefs_ewald,
            volume,
            gmax_ewald_idx,
            rank,
        )
        overlap = overlap_sr + overlap_lr

    q = 4.0 * np.pi * pwc_g0
    try:
        solved = np.linalg.solve(overlap, np.column_stack([w, q]))
    except np.linalg.LinAlgError:
        if singular_handler is not None:
            singular_handler(overlap, geom_idx)
        raise
    sinv_w, sinv_q = solved[:, 0], solved[:, 1]
    lagrange_multiplier = (np.dot(q, sinv_w) - n_elec) / np.dot(q, sinv_q)
    coefficients = sinv_w - lagrange_multiplier * sinv_q

    return FitResult(
        coefficients=coefficients,
        overlap=overlap,
        nside=nside,
        dr=dr,
        origin=origin,
        volume=volume,
        gidx=gidx,
        Gvec_half=Gvec_half,
        knorm_vec=knorm_vec,
        rho_ks_rec=rho_ks_rec,
        pwc_prim_re=pwc_prim_re,
        pwc_prim_im=pwc_prim_im,
        contraction=contraction,
        gcuts=gcuts,
    )


def save_fit(inp, geom_idx: int, result: FitResult) -> None:
    """Write a fit using SALTED's canonical coefficient/packed-overlap layout."""
    np.save(
        osp.join(
            inp.salted.saltedpath, "coefficients", f"coefficients_conf{geom_idx}.npy"
        ),
        result.coefficients,
    )
    save_overlap(
        osp.join(inp.salted.saltedpath, "overlaps", f"overlap_conf{geom_idx}.npy"),
        result.overlap,
    )


def _cp2k_cube_path(inp, geom_idx: int) -> str:
    matches = glob.glob(
        osp.join(inp.qm.path2qm, f"conf_{geom_idx + 1}", "*ELECTRON_DENSITY-1_0.cube")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"conf_{geom_idx + 1}: expected exactly one *ELECTRON_DENSITY-1_0.cube, found {matches}"
        )
    return matches[0]


def main(conf_start: int, conf_end: int) -> None:
    """CP2K CLI adapter around the shared fitting implementation."""
    inp = ParseConfig().parse_input()
    comm, size, rank, parallel = detect_mpi()
    if rank == 0:
        print(f"Parallel run over {size} tasks", flush=True)
        os.makedirs(osp.join(inp.salted.saltedpath, "coefficients"), exist_ok=True)
        os.makedirs(osp.join(inp.salted.saltedpath, "overlaps"), exist_ok=True)
    if parallel:
        comm.Barrier()

    conf_list = np.arange(conf_start, conf_end + 1)
    if parallel:
        check_MPI_tasks_count(comm, len(conf_list), "configurations")
        conf_range = distribute_jobs(comm, conf_list)
        print(f"Task {rank + 1} handles configurations: {conf_range}", flush=True)
    else:
        conf_range = conf_list

    bdir = osp.join(inp.salted.saltedpath, "basis")
    pseudocharge, rloc = read_local_pseudo(inp.system.species, bdir)
    ctx = build_fit_context(inp, pseudocharge)
    started = time.time()

    for geom_idx in conf_range:
        geom_idx = int(geom_idx)
        result = fit_one(ctx, geom_idx, _cp2k_cube_path(inp, geom_idx), rank)
        save_fit(inp, geom_idx, result)

        if inp.qm.dfmetric == "coulomb":
            atomic_symbols = ctx.atomic_symbols[geom_idx]
            atomic_coords = ctx.atomic_coords[geom_idx]
            natoms = int(ctx.natoms[geom_idx])
            rho_n = get_rho_n(
                result.nside,
                result.dr,
                result.origin,
                natoms,
                atomic_coords,
                atomic_symbols,
                pseudocharge,
                rloc,
            )
            rho_n_rec = np.fft.fftn(rho_n).ravel()[result.gidx] * np.prod(result.dr)
            energies = compute_hartree_energy(
                result.coefficients,
                result.overlap,
                atomic_coords,
                atomic_symbols,
                rho_n_rec,
                result.Gvec_half,
                result.knorm_vec,
                ctx.lmax_numba,
                ctx.npgf,
                result.pwc_prim_re,
                result.pwc_prim_im,
                result.contraction,
                result.gcuts,
                result.volume,
            )
            print(
                f"conf {geom_idx + 1}: Hartree energy = {energies[0]:.8f} Ha",
                flush=True,
            )
            if inp.salted.verbose:
                print(
                    f"conf {geom_idx + 1}: E_ee = {energies[1]:.8f} Ha, "
                    f"E_en = {energies[2]:.8f} Ha, E_nn = {energies[3]:.8f} Ha",
                    flush=True,
                )

    if inp.salted.verbose:
        print(f"Total density fitting time: {time.time() - started:.2f}s", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(
            "usage: python -m salted.cp2k.density_fitting CONF_START CONF_END"
        )
    main(int(sys.argv[1]), int(sys.argv[2]))
