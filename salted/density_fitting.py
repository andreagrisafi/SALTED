"""Backend-independent density fitting on Gaussian cube grids."""

from __future__ import annotations

import os.path as osp
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from ase.io.cube import read_cube as ase_read_cube
from ase.units import Bohr as ase_bohr

from salted.constants import bohr2angs
from salted.cp2k.utils import (
    build_contraction_matrix,
    build_gcutoff,
    get_basis_set_info_numba,
    get_w_prim,
    gto_rec,
    gto_rec_ewald,
    gto_rec_g0,
    gto_rec_prim,
    overlap_coulomb_real,
    overlap_coulomb_rec,
    overlap_identity,
    pair_cutoffs,
    setup_pyscf_ewald,
    setup_pyscf_species,
)
from salted.sys_utils import read_system, save_overlap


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
    """Fit outputs and reusable reciprocal-space intermediates."""

    coefficients: np.ndarray
    overlap: np.ndarray
    nside: tuple[int, int, int]
    voxel: np.ndarray
    cell: np.ndarray
    origin: np.ndarray
    volume: float
    dV: float
    gidx: np.ndarray
    Gvec_half: np.ndarray
    knorm_vec: np.ndarray
    rho_ks_rec: np.ndarray
    pwc_prim_re: object
    pwc_prim_im: object
    contraction: np.ndarray
    gcuts: object


def cell_from_voxel(nside, voxel: np.ndarray) -> np.ndarray:
    """Return the full cell whose row vectors contain ``nside`` voxels."""
    nside_array = np.asarray(nside, dtype=float)
    voxel_array = np.asarray(voxel, dtype=float)
    if nside_array.shape != (3,) or voxel_array.shape != (3, 3):
        raise ValueError(
            f"expected nside (3,) and voxel (3, 3), got "
            f"{nside_array.shape} and {voxel_array.shape}"
        )
    cell = nside_array[:, None] * voxel_array
    if abs(np.linalg.det(cell)) <= 1.0e-15:
        raise ValueError("cube voxel vectors define a singular cell")
    return cell


def read_density_cube(
    path: str,
) -> tuple[np.ndarray, tuple[int, int, int], np.ndarray, np.ndarray]:
    """Read cube density, voxel vectors, and origin in atomic units.

    ``voxel`` is a 3x3 matrix whose rows are the three cube voxel vectors.
    It therefore preserves rotated and triclinic grids instead of reducing
    them to three diagonal spacings.
    """
    with open(path) as handle:
        cube = ase_read_cube(handle, read_data=True)
    density = np.asarray(cube["data"], dtype=np.float64)
    voxel = np.asarray(cube["spacing"], dtype=float) / ase_bohr
    origin = np.asarray(cube["origin"], dtype=float) / ase_bohr
    nside = tuple(int(n) for n in density.shape)
    cell_from_voxel(nside, voxel)
    return density, nside, voxel, origin


def build_gvec(
    nside, voxel: np.ndarray, df_metric: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the sorted reciprocal half-grid for a general cube cell.

    The half-space is selected from integer FFT indices rather than Cartesian
    components. This pairs ``G`` and ``-G`` robustly for rotated cells where a
    Cartesian component that is mathematically zero may not be exactly zero.
    """
    if df_metric not in ("identity", "coulomb"):
        raise ValueError(f"unsupported density-fitting metric {df_metric!r}")

    nside = tuple(int(n) for n in nside)
    cell = cell_from_voxel(nside, voxel)
    axes = [np.fft.fftfreq(n, 1.0 / n) for n in nside]
    m1, m2, m3 = np.meshgrid(*axes, indexing="ij")
    mvec = np.stack((m1.ravel(), m2.ravel(), m3.ravel()), axis=-1)
    mask = (
        (mvec[:, 2] > 0)
        | ((mvec[:, 2] == 0) & (mvec[:, 1] > 0))
        | ((mvec[:, 2] == 0) & (mvec[:, 1] == 0) & (mvec[:, 0] >= 0))
    )
    gidx = np.flatnonzero(mask)
    if df_metric == "coulomb":
        gidx = gidx[np.any(mvec[gidx] != 0, axis=1)]

    reciprocal = 2.0 * np.pi * np.linalg.inv(cell).T
    Gvec_half = mvec[gidx] @ reciprocal
    knorm_vec = np.linalg.norm(Gvec_half, axis=1)
    order = np.argsort(knorm_vec)
    return Gvec_half[order], knorm_vec[order], gidx[order]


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
    basis_dir = osp.join(inp.salted.saltedpath, "basis")
    lmax_numba, nmax_numba, npgf, nbasis, alphas, contranorm = get_basis_set_info_numba(
        lmax, nmax, species, inp.qm.dfbasis, basis_dir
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
    df_metric = ctx.inp.qm.dfmetric
    atomic_symbols = ctx.atomic_symbols[geom_idx]
    atomic_coords = ctx.atomic_coords[geom_idx]
    natoms = int(ctx.natoms[geom_idx])

    ntype = {spe: atomic_symbols.count(spe) for spe in ctx.species}
    n_elec = sum(ctx.pseudocharge[spe] * ntype[spe] for spe in ctx.species)
    ncoefs = sum(ctx.nbasis[spe] * ntype[spe] for spe in ctx.species)

    rho_ks, nside, voxel, origin = read_density_cube(cube_path)
    cell = cell_from_voxel(nside, voxel)
    volume = abs(float(np.linalg.det(cell)))
    dV = volume / float(np.prod(nside))

    Gvec_half, knorm_vec, gidx = build_gvec(nside, voxel, df_metric)
    rho_ks_rec = np.fft.fftn(rho_ks).ravel()[gidx] * dV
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
        voxel=voxel,
        cell=cell,
        origin=origin,
        volume=volume,
        dV=dV,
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
