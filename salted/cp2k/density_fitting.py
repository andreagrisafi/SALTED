"""CP2K adapter for SALTED's backend-independent density fitter."""

import glob
import os
import os.path as osp
import sys
import time

import numpy as np

from salted.density_fitting import (
    FitContext,
    FitResult,
    build_fit_context,
    fit_one,
    read_density_cube,
    save_fit,
)
from salted.cp2k.utils import (
    compute_hartree_energy,
    get_rho_n,
    read_local_pseudo,
)
from salted.sys_utils import (
    ParseConfig,
    check_MPI_tasks_count,
    detect_mpi,
    distribute_jobs,
)

__all__ = [
    "FitContext",
    "FitResult",
    "build_fit_context",
    "fit_one",
    "read_density_cube",
    "save_fit",
]


def _cp2k_cube_path(inp, geom_idx: int) -> str:
    matches = glob.glob(
        osp.join(inp.qm.path2qm, f"conf_{geom_idx + 1}", "*ELECTRON_DENSITY-1_0.cube")
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"conf_{geom_idx + 1}: expected exactly one "
            f"*ELECTRON_DENSITY-1_0.cube, found {matches}"
        )
    return matches[0]


def _orthogonal_spacing(voxel: np.ndarray) -> np.ndarray:
    """Return diagonal spacings required by the legacy GTH core-charge grid."""
    off_diagonal = voxel - np.diag(np.diag(voxel))
    if not np.allclose(off_diagonal, 0.0, atol=1.0e-12):
        raise ValueError(
            "the CP2K Hartree diagnostic currently requires an orthogonal cube grid"
        )
    return np.diag(voxel)


def main(conf_start: int, conf_end: int) -> None:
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

    basis_dir = osp.join(inp.salted.saltedpath, "basis")
    pseudocharge, rloc = read_local_pseudo(inp.system.species, basis_dir)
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
            dr = _orthogonal_spacing(result.voxel)
            rho_n = get_rho_n(
                result.nside,
                dr,
                result.origin,
                natoms,
                atomic_coords,
                atomic_symbols,
                pseudocharge,
                rloc,
            )
            rho_n_rec = np.fft.fftn(rho_n).ravel()[result.gidx] * result.dV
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
