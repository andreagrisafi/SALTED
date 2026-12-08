"""Quantum ESPRESSO adapter for SALTED's shared cube-density fitter.

Gaussian projection, overlap metrics, charge-constrained fitting, general-cell
cube handling, and output serialization live in ``salted.density_fitting``.
QE contributes its cube filename, UPF data, and electrostatic diagnostic.
"""

import argparse
import os
import os.path as osp
import re
import time

import numpy as np
from ase.io import read

from salted.density_fitting import build_fit_context, fit_one, save_fit
from salted.qe.electrostatic_energy import (
    fit_electrostatic_energies,
    format_electrostatics,
    parse_upf_local,
)
from salted.qe.qe2cube import CUBE_FNAME
from salted.sys_utils import (
    ARGHELP_INDEX_STR,
    ParseConfig,
    check_MPI_tasks_count,
    detect_mpi,
    distribute_jobs,
    parse_index_str,
)

UPF_Z_VALENCE_RE = re.compile(r'z_valence\s*=\s*"\s*([\d.eE+-]+)\s*"', re.IGNORECASE)


def read_pseudocharge(species: list[str], inp) -> dict[str, float]:
    """Read each species' valence charge from its configured UPF header."""
    pseudo_map = inp.qm.pseudopotentials.to_dict()
    pseudocharge = {}
    for spe in species:
        upf_path = osp.join(inp.qm.pseudo_dir, pseudo_map[spe])
        with open(upf_path) as handle:
            match = UPF_Z_VALENCE_RE.search(handle.read())
        if match is None:
            raise ValueError(f"Could not find z_valence in {upf_path}")
        pseudocharge[spe] = float(match.group(1))
    return pseudocharge


def read_upf_locals(species: list[str], inp) -> dict:
    """Read the local UPF potential needed by the QE energy diagnostic."""
    pseudo_map = inp.qm.pseudopotentials.to_dict()
    return {
        spe: parse_upf_local(osp.join(inp.qm.pseudo_dir, pseudo_map[spe]))
        for spe in species
    }


def _basis_index_labels(ctx, geom_idx: int) -> list[tuple[int, str, int, int, int]]:
    labels = []
    for atom_idx, spe in enumerate(ctx.atomic_symbols[geom_idx]):
        for angular_momentum in range(ctx.lmax[spe] + 1):
            for radial_idx in range(ctx.nmax[(spe, angular_momentum)]):
                for magnetic_idx in range(-angular_momentum, angular_momentum + 1):
                    labels.append(
                        (
                            atom_idx,
                            spe,
                            radial_idx,
                            angular_momentum,
                            magnetic_idx,
                        )
                    )
    return labels


def diagnose_overlap_conditioning(
    overlap: np.ndarray,
    labels: list[tuple[int, str, int, int, int]],
    n_report: int = 5,
    rel_threshold: float = 1.0e-8,
) -> float:
    """Report auxiliary functions dominating the smallest overlap eigenmodes."""
    eigenvalues, eigenvectors = np.linalg.eigh(overlap)
    order = np.argsort(eigenvalues)
    eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    largest = eigenvalues[-1]
    condition = float(largest / eigenvalues[0]) if eigenvalues[0] > 0 else float("inf")
    n_bad = int(np.sum(eigenvalues < rel_threshold * largest))
    print(
        f"    cond(S) = {condition:.3e}; {n_bad} eigenvalue(s) below "
        f"{rel_threshold:.0e} x largest"
    )
    for idx in range(min(n_report, len(eigenvalues))):
        vector = eigenvectors[:, idx]
        contributors = ", ".join(
            f"{labels[i]}:{vector[i]:+.2f}"
            for i in np.argsort(np.abs(vector))[::-1][:5]
        )
        print(f"    eigenvalue[{idx}] = {eigenvalues[idx]:.3e}: {contributors}")
    return condition


def main(geom_indexes: list[int] | None) -> None:
    inp = ParseConfig().parse_input()
    if inp.qm.qmcode.lower() != "qe":
        raise ValueError(f"qm.qmcode must be 'qe', got {inp.qm.qmcode!r}")

    ndata = len(read(inp.system.filename, ":"))
    indexes = (
        list(range(ndata))
        if geom_indexes is None
        else [i for i in geom_indexes if i < ndata]
    )
    comm, _size, rank, parallel = detect_mpi()
    if rank == 0:
        os.makedirs(osp.join(inp.salted.saltedpath, "coefficients"), exist_ok=True)
        os.makedirs(osp.join(inp.salted.saltedpath, "overlaps"), exist_ok=True)
    if parallel:
        comm.Barrier()
        check_MPI_tasks_count(comm, len(indexes), "configurations")
    my_indexes = distribute_jobs(comm, indexes)

    if inp.qm.dfmetric == "coulomb":
        upf_local = read_upf_locals(inp.system.species, inp)
        pseudocharge = {spe: data[2] for spe, data in upf_local.items()}
    else:
        upf_local = None
        pseudocharge = read_pseudocharge(inp.system.species, inp)
    ctx = build_fit_context(inp, pseudocharge)
    started = time.time()

    def handle_singular(overlap: np.ndarray, geom_idx: int) -> None:
        print(
            f"[conf {geom_idx + 1}] singular overlap matrix; smallest modes:",
            flush=True,
        )
        diagnose_overlap_conditioning(overlap, _basis_index_labels(ctx, geom_idx))

    for geom_idx in my_indexes:
        geom_idx = int(geom_idx)
        cube_path = osp.join(inp.qm.path2qm, f"conf_{geom_idx + 1}", CUBE_FNAME)
        if not osp.isfile(cube_path):
            raise FileNotFoundError(
                f"{cube_path} not found; supply it or run `python -m salted.qe.qe2cube`"
            )
        result = fit_one(ctx, geom_idx, cube_path, rank, handle_singular)
        if inp.salted.verbose:
            condition = np.linalg.cond(result.overlap)
            warning = " -- coefficients may be unreliable" if condition > 1.0e8 else ""
            print(
                f"[conf {geom_idx + 1}] cond(S) = {condition:.3e}{warning}", flush=True
            )
        save_fit(inp, geom_idx, result)

        if upf_local is not None:
            energy_started = time.time()
            try:
                energies = fit_electrostatic_energies(
                    ctx, result, geom_idx, upf_local
                )
            except Exception as exc:
                print(
                    f"[conf {geom_idx + 1}] WARNING: electrostatic energy "
                    f"evaluation failed ({exc}); fit is unaffected",
                    flush=True,
                )
            else:
                print(
                    format_electrostatics(geom_idx + 1, energies, inp.salted.verbose),
                    flush=True,
                )
            if inp.salted.verbose:
                print(
                    f"[conf {geom_idx + 1}] time to compute electrostatic energy: "
                    f"{time.time() - energy_started:.2f}s",
                    flush=True,
                )

    if inp.salted.verbose:
        print(
            f"[rank {rank}] Total density fitting time: {time.time() - started:.2f}s",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--idx", default="all", help=ARGHELP_INDEX_STR)
    args = parser.parse_args()
    main(parse_index_str(args.idx))
