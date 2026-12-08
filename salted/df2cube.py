"""Backend-independent reconstruction of fitted densities on cube grids."""

import os
import os.path as osp

import numpy as np
from ase.units import Bohr as ase_bohr
from scipy import special
from scipy.interpolate import interp1d

from salted.basis_client import BasisClient
from salted.density_fitting import cell_from_voxel, read_density_cube
from salted.sys_utils import (
    ParseConfig,
    check_MPI_tasks_count,
    detect_mpi,
    distribute_jobs,
    format_index_ranges,
)


def cube_grid_points(nside, voxel: np.ndarray) -> np.ndarray:
    """Return cube grid positions relative to the cube origin."""
    axes = [np.arange(int(n)) for n in nside]
    ijk = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return ijk.reshape((-1, 3)) @ np.asarray(voxel, dtype=float)


def cell_heights(cell: np.ndarray) -> np.ndarray:
    """Return perpendicular heights associated with the three cell vectors."""
    cell = np.asarray(cell, dtype=float)
    volume = abs(float(np.linalg.det(cell)))
    faces = np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]])
    areas = np.linalg.norm(faces, axis=1)
    if volume <= 1.0e-15 or np.any(areas <= 1.0e-15):
        raise ValueError("cannot reconstruct density on a singular cell")
    return volume / areas


def periodic_offsets(periodicity: str, repmax: np.ndarray):
    """Yield integer lattice translations for the requested periodicity."""
    if periodicity == "3D":
        for ix in range(-repmax[0], repmax[0] + 1):
            for iy in range(-repmax[1], repmax[1] + 1):
                for iz in range(-repmax[2], repmax[2] + 1):
                    yield np.array([ix, iy, iz])
    elif periodicity == "2D":
        for ix in range(-repmax[0], repmax[0] + 1):
            for iy in range(-repmax[1], repmax[1] + 1):
                yield np.array([ix, iy, 0])
    elif periodicity == "0D":
        yield np.zeros(3, dtype=int)
    else:
        raise ValueError(f"unsupported periodicity {periodicity!r}")


def real_spherical_harmonics(
    angular_momentum: int, theta: np.ndarray, phi: np.ndarray
) -> np.ndarray:
    """Real spherical harmonics in SALTED's ``m=-l..l`` convention."""
    harmonics = np.zeros((2 * angular_momentum + 1, len(theta)))
    lm = 0
    for m in range(-angular_momentum, 1):
        ylm = special.sph_harm_y(angular_momentum, m, theta, phi)
        if m == 0:
            harmonics[lm] = np.real(ylm) / np.sqrt(2.0)
            lm += angular_momentum + 1
        else:
            harmonics[lm] = -np.imag(ylm)
            harmonics[lm - 2 * m] = np.real(ylm)
            lm += 1
    return harmonics * np.sqrt(2.0)


def _basis_interpolants(inp, species, lmax, nmax):
    basis_dir = osp.join(inp.salted.saltedpath, "basis")
    alphas = {}
    contractions = {}
    cutoffs = {}
    for spe in species:
        for angular_momentum in range(lmax[spe] + 1):
            key = (spe, angular_momentum)
            alphas[key] = np.atleast_1d(
                np.loadtxt(
                    osp.join(
                        basis_dir,
                        f"{spe}-{inp.qm.dfbasis}-alphas-L{angular_momentum}.dat",
                    )
                )
            )
            contractions[key] = np.atleast_2d(
                np.loadtxt(
                    osp.join(
                        basis_dir,
                        f"{spe}-{inp.qm.dfbasis}-contra-L{angular_momentum}.dat",
                    )
                )
            )
            primitive_cutoffs = (
                np.sqrt(
                    (2.0 + angular_momentum)
                    / (2.0 * alphas[key])
                )
                * 4.0
            )
            cutoffs[key] = float(np.max(primitive_cutoffs))

    interpolants = {}
    ngrid = 20000
    for spe in species:
        for angular_momentum in range(lmax[spe] + 1):
            key = (spe, angular_momentum)
            rvec = np.linspace(0.0, cutoffs[key], ngrid)
            exponent_sums = alphas[key][:, None] + alphas[key][None, :]
            radial_overlap = (
                0.5
                * special.gamma(angular_momentum + 1.5)
                / exponent_sums ** (angular_momentum + 1.5)
            )
            primitives = (
                rvec[None, :] ** angular_momentum
                * np.exp(-alphas[key][:, None] * rvec[None, :] ** 2)
            )
            for radial_idx in range(nmax[key]):
                contraction = contractions[key][radial_idx]
                norm = float(contraction @ radial_overlap @ contraction)
                radial = contraction @ primitives / np.sqrt(norm)
                interpolants[(spe, angular_momentum, radial_idx)] = interp1d(
                    rvec, radial, kind="quadratic"
                )
    return cutoffs, interpolants


def build(structure, coefs, cubename, refcube, comm=None, size=None, rank=None):
    """Reconstruct a density from coefficients and write it as a cube file."""
    inp = ParseConfig().parse_input()
    saltedpath = inp.salted.saltedpath
    species = inp.system.species

    detected_comm, detected_size, detected_rank, parallel = detect_mpi()
    comm = detected_comm if comm is None else comm
    size = detected_size if size is None else size
    rank = detected_rank if rank is None else rank

    lmax, nmax = BasisClient(data_fpath=inp.qm.dfbasis_file).read(inp.qm.dfbasis)
    atomic_symbols_all = structure.get_chemical_symbols()
    atoms_idx = [
        atom_idx
        for atom_idx, spe in enumerate(atomic_symbols_all)
        if spe in species
    ]
    atomic_symbols = [atomic_symbols_all[atom_idx] for atom_idx in atoms_idx]
    valences = structure.get_atomic_numbers()[atoms_idx]
    coords = structure.get_positions()[atoms_idx] / ase_bohr
    structure_cell = np.asarray(structure.get_cell(), dtype=float) / ase_bohr
    natoms = len(atomic_symbols)

    if rank == 0:
        print("Reading auxiliary basis info...")
    cutoffs, interpolants = _basis_interpolants(inp, species, lmax, nmax)

    naux = sum(
        nmax[(spe, angular_momentum)] * (2 * angular_momentum + 1)
        for spe in atomic_symbols
        for angular_momentum in range(lmax[spe] + 1)
    )
    if rank == 0:
        print("Number of auxiliary functions:", naux)
    if naux != len(coefs):
        raise ValueError(
            f"inconsistent coefficients and auxiliary basis: {len(coefs)} != {naux}"
        )

    if len(refcube) == 1:
        rho_qm, nside, voxel, origin = read_density_cube(refcube[0])
        rho_qm = rho_qm.ravel()
    elif len(refcube) == 0:
        nside = (200, 200, 200)
        voxel = structure_cell / np.asarray(nside)[:, None]
        origin = np.zeros(3)
        rho_qm = None
    else:
        raise ValueError("refcube must contain zero or one path")

    npoints = int(np.prod(nside))
    cell = cell_from_voxel(nside, voxel)
    volume = abs(float(np.linalg.det(cell)))
    dV = volume / npoints
    heights = cell_heights(cell)
    grid_regular = cube_grid_points(nside, voxel)
    if rank == 0:
        print("Number of grid points:", npoints)
        print("Reconstructing the electron density in real space...")

    if parallel:
        check_MPI_tasks_count(comm, natoms)
        atoms_range = distribute_jobs(comm, np.arange(natoms, dtype=int))
        if inp.salted.verbose:
            print(
                f"Task {rank} handles atoms: "
                f"{format_index_ranges(atoms_range, True)}",
                flush=True,
            )
    else:
        atoms_range = np.arange(natoms, dtype=int)

    coefficient_offsets = np.zeros(natoms + 1, dtype=int)
    for atom_idx, spe in enumerate(atomic_symbols):
        coefficient_offsets[atom_idx + 1] = coefficient_offsets[atom_idx] + sum(
            nmax[(spe, angular_momentum)] * (2 * angular_momentum + 1)
            for angular_momentum in range(lmax[spe] + 1)
        )

    rhor = np.zeros(npoints)
    for atom_idx in atoms_range:
        spe = atomic_symbols[atom_idx]
        coefficient_idx = coefficient_offsets[atom_idx]
        for angular_momentum in range(lmax[spe] + 1):
            cutoff = cutoffs[(spe, angular_momentum)]
            if inp.qm.periodic == "0D":
                repmax = np.zeros(3, dtype=int)
            else:
                repmax = np.maximum(np.ceil(cutoff / heights).astype(int) + 1, 1)

            for radial_idx in range(nmax[(spe, angular_momentum)]):
                width = 2 * angular_momentum + 1
                coef = coefs[coefficient_idx : coefficient_idx + width]
                for offset in periodic_offsets(inp.qm.periodic, repmax):
                    coord = coords[atom_idx] - origin + offset @ cell
                    dvec = grid_regular - coord
                    d2list = np.einsum("ij,ij->i", dvec, dvec)
                    indices = np.flatnonzero(d2list <= cutoff**2)
                    rr = dvec[indices]
                    radius = np.linalg.norm(rr, axis=1) + 1.0e-12
                    theta = np.arccos(rr[:, 2] / radius)
                    phi = np.arctan2(rr[:, 1], rr[:, 0])
                    harmonics = real_spherical_harmonics(
                        angular_momentum, theta, phi
                    )
                    radial = interpolants[
                        (spe, angular_momentum, radial_idx)
                    ](radius)
                    rhor[indices] += coef @ (harmonics * radial[None, :])
                coefficient_idx += width

    if parallel:
        comm.Barrier()
        for start in range(0, len(rhor), 100):
            stop = min(start + 100, len(rhor))
            rhor[start:stop] = comm.allreduce(rhor[start:stop])

    if rank != 0:
        return None

    n_electrons = float(np.sum(rhor) * dV)
    print("Integral = ", n_electrons)
    error_pct = None
    if rho_qm is not None and inp.salted.saltedtype == "density":
        error_pct = (
            float("nan")
            if n_electrons == 0.0
            else float(
                np.sum(np.abs(rhor - rho_qm)) * dV / n_electrons * 100.0
            )
        )
        print("% MAE =", error_pct)

    output_dir = osp.join(saltedpath, "cubes")
    os.makedirs(output_dir, exist_ok=True)
    output_path = osp.join(output_dir, cubename)
    with open(output_path, "w") as cubefile:
        print("Reconstructed electron density", file=cubefile)
        print("CUBE FORMAT", file=cubefile)
        print(natoms, *origin, file=cubefile)
        for axis in range(3):
            print(nside[axis], *voxel[axis], file=cubefile)
        for atom_idx in range(natoms):
            print(
                valences[atom_idx],
                float(valences[atom_idx]),
                *coords[atom_idx],
                file=cubefile,
            )
        for value in rhor:
            print(value, file=cubefile)

    return n_electrons, error_pct
