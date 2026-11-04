"""QE command-line adapter for SALTED's shared Gaussian cube reconstruction.

The reconstruction mathematics, real spherical harmonics, periodic-image sums,
cube parsing and cube writing are provided by ``salted.cp2k.df2cube`` because
they depend on SALTED's auxiliary Gaussian basis, not on the DFT backend.
"""

import argparse
import os.path as osp

import numpy as np
from ase.io import read

from salted.cp2k.df2cube import build as reconstruct_density
from salted.qe.qe2cube import CUBE_FNAME
from salted.qe.xyz2sys import STRUCTURE_FNAME
from salted.sys_utils import ARGHELP_INDEX_STR, ParseConfig, detect_mpi, parse_index_str

RECONSTRUCTED_CUBE_SUFFIX = "_reconstructed.cube"


def reconstruct_one(inp, geom_idx: int) -> None:
    """Reconstruct one QE density using SALTED's backend-independent implementation."""
    conf_dir = osp.join(inp.qm.path2qm, f"conf_{geom_idx + 1}")
    structure_path = osp.join(conf_dir, STRUCTURE_FNAME)
    reference_path = osp.join(conf_dir, CUBE_FNAME)
    coefficients_path = osp.join(
        inp.salted.saltedpath, "coefficients", f"coefficients_conf{geom_idx}.npy"
    )
    for required in (structure_path, reference_path, coefficients_path):
        if not osp.isfile(required):
            raise FileNotFoundError(required)

    structure = read(structure_path)
    coefficients = np.load(coefficients_path)
    comm, size, rank, _ = detect_mpi()
    reconstruct_density(
        structure,
        coefficients,
        f"conf_{geom_idx + 1}{RECONSTRUCTED_CUBE_SUFFIX}",
        [reference_path],
        comm,
        size,
        rank,
    )


def main(geom_indexes: list[int] | None) -> None:
    inp = ParseConfig().parse_input()
    if inp.qm.qmcode.lower() != "qe":
        raise ValueError(f"qm.qmcode must be 'qe', got {inp.qm.qmcode!r}")
    ndata = len(read(inp.system.filename, ":"))
    indexes = (
        range(ndata) if geom_indexes is None else (i for i in geom_indexes if i < ndata)
    )
    for geom_idx in indexes:
        reconstruct_one(inp, int(geom_idx))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--idx", default="all", help=ARGHELP_INDEX_STR)
    args = parser.parse_args()
    main(parse_index_str(args.idx))
