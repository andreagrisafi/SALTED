# ruff: noqa: E501
import os
import os.path as osp
import re
from typing import Literal

import h5py
import numpy as np
import yaml
from ase.io import read

from salted.constants import bohr2angs
from salted.basis_client import BasisClient


def build_featomic_hyper_params(rep_cfg) -> dict:
    """Return the featomic kwargs dict for a single representation config.

    Args:
        rep_cfg: a rep config object with fields type, rcut, sig, nrad, nang
                 (as returned by inp.descriptor.rep1 / rep2).

    Returns:
        dict: hyperparameter dict ready to be passed to SphericalExpansion
              (for type="rho") or LodeSphericalExpansion (for type="V").
    """
    if rep_cfg.type == "rho":
        return {
            "cutoff": {"radius": rep_cfg.rcut, "smoothing": {"type": "ShiftedCosine", "width": 0.1}},
            "density": {"type": "Gaussian", "width": rep_cfg.sig},
            "basis": {
                "type": "TensorProduct",
                "max_angular": rep_cfg.nang,
                "radial": {"type": "Gto", "max_radial": rep_cfg.nrad - 1},
                "spline_accuracy": 1e-06,
            },
        }
    elif rep_cfg.type == "V":
        return {
            "density": {"type": "SmearedPowerLaw", "smearing": rep_cfg.sig, "exponent": 1},
            "basis": {
                "type": "TensorProduct",
                "max_angular": rep_cfg.nang,
                "radial": {
                    "type": "Gto",
                    "max_radial": rep_cfg.nrad - 1,
                    "radius": rep_cfg.rcut,
                },
                "spline_accuracy": 1e-06,
            },
        }
    else:
        raise ValueError(f"Unknown representation type '{rep_cfg.type}': must be 'rho' or 'V'.")


def get_dfbasis_dirs(inp):
    """return the density-fitting basis and the folders of the fitted data (overlaps and coefficients)
    """

    if not inp.lr.enabled:
        return inp.qm.dfbasis, inp.qm.dfbasis_file, "coefficients", "overlaps"

    from salted.cp2k.utils import lr_basis_settings

    dfbasis, _, _ = lr_basis_settings(inp) # get the LR basis
    dfbasis_file = osp.join(inp.salted.saltedpath, "basis", "lr_basis.yaml") # the LR basis file is in basis/lr_basis.yaml
    if not osp.exists(dfbasis_file):  # checked here, as BasisClient would create an empty file
        raise FileNotFoundError(f"{dfbasis_file} not found (lr.enabled is True), run salted.cp2k.LR_density_fitting first!")

    return dfbasis, dfbasis_file, "coefficients_lr", "overlaps_lr"


def read_system(filename: str = None, spelist: list[str] = None, dfbasis: str = None, dfbasis_file: str = None):
    """read a geometry file and return the formatted information

    Args:
        filename (str, optional): geometry file. Defaults to None.
        spelist (list[str], optional): list of species. Defaults to None.
        dfbasis (str, optional): density fitting basis. Defaults to None.
        dfbasis_file (str, optional): basis dataset file holding dfbasis. Defaults to inp.qm.dfbasis_file.

    Notes:
        By default (all parameters are None), it reads the geometry file for training dataset,
        with the basis of get_dfbasis_dirs (the LR basis if inp.lr.enabled).
        If one wants to read other files, please specify all the parameters (filename, spelist, dfbasis),
        the basis is then read from dfbasis_file (default inp.qm.dfbasis_file).

    Returns:
        speclist (list[str]): list of species
        lmax (dict[str, int]): maximum l for each species
        nmax (dict[tuple[str, int], int]): maximum n for each species and l
        llmax (int): maximum l in the system
        nnmax (int): maximum n in the system
        ndata (int): number of configurations
        atomic_symbols (list[list[str]]): list of atomic symbols for each configuration
        natoms (numpy.ndarray): number of atoms for each configuration, shape (ndata,)
        natmax (int): maximum number of atoms in the system
    """

    inp = ParseConfig().parse_input()

    if (filename is None) and (spelist is None) and (dfbasis is None):
        filename = inp.system.filename
        spelist = inp.system.species
        dfbasis, dfbasis_file, _, _ = get_dfbasis_dirs(inp)
    elif (filename is not None) and (spelist is not None) and (dfbasis is not None):
        if dfbasis_file is None:
            dfbasis_file = inp.qm.dfbasis_file
    else:
        raise ValueError(
            "Invalid parameters, should be either all None or all not None, "
            "please check the docstring for more details."
        )

    # read basis (optionally from an external file: inp.qm.dfbasis_file, or basis/lr_basis.yaml if lr.enabled)
    [lmax, nmax] = BasisClient(data_fpath=dfbasis_file).read(dfbasis)
    llist = []
    nlist = []
    for spe in spelist:
        llist.append(lmax[spe])
        for l in range(lmax[spe] + 1):
            nlist.append(nmax[(spe, l)])
    nnmax = max(nlist)
    llmax = max(llist)

    # read system
    xyzfile = read(filename, ":", parallel=False)
    ndata = len(xyzfile)
    
    # Define system excluding atoms that belong to species not listed in SALTED input
    atomic_symbols = []
    atomic_coords  = []
    natoms = np.zeros(ndata, int)
    for iconf in range(len(xyzfile)):
        atomic_symbols.append(xyzfile[iconf].get_chemical_symbols())
        natoms_total = len(atomic_symbols[iconf])
        xyzfile[iconf].wrap()
        atomic_coords.append( xyzfile[iconf].get_positions() / bohr2angs )
        excluded_species = []
        for iat in range(natoms_total):
            spe = atomic_symbols[iconf][iat]
            if spe not in spelist:
                excluded_species.append(spe)
        excluded_species = set(excluded_species)
        for spe in excluded_species:
            mask = [s != spe for s in atomic_symbols[iconf]]
            atomic_symbols[iconf] = list(filter(lambda a: a != spe, atomic_symbols[iconf]))
            atomic_coords[iconf] = np.array(atomic_coords[iconf])[mask]
        natoms[iconf] = int(len(atomic_symbols[iconf]))

    # Define maximum number of atoms
    natmax = max(natoms)

    return spelist, lmax, nmax, llmax, nnmax, ndata, atomic_symbols, atomic_coords, natoms, natmax


def get_atom_idx(ndata, natoms, spelist, atomic_symbols):
    # initialize useful arrays
    atom_idx = {}
    natom_dict = {}
    for iconf in range(ndata):
        for spe in spelist:
            atom_idx[(iconf, spe)] = []
            natom_dict[(iconf, spe)] = 0
        for iat in range(natoms[iconf]):
            spe = atomic_symbols[iconf][iat]
            if spe in spelist:
                atom_idx[(iconf, spe)].append(iat)
                natom_dict[(iconf, spe)] += 1

    return atom_idx, natom_dict


def init_property_file(propname, saltedpath, vdir, Menv, zeta, ntrain, reg_log10_intstr, rank, size, comm):
    """Initialize files for printing the specified physical quantity"""

    pfname = osp.join(saltedpath, vdir, f"M{Menv}_zeta{zeta}", f"N{ntrain}_reg{reg_log10_intstr}", f"{propname}.dat")

    if rank == 0 and os.path.exists(pfname):
        os.remove(pfname)

    if size > 1:
        comm.Barrier()

    pfile = open(pfname, "a")

    return pfile


def detect_mpi():
    """Detect if the script was launched with mpirun/mpiexec.

    Returns:
        tuple: A tuple containing (comm, size, rank, parallel) where:
            - comm: MPI communicator object or None
            - size: Number of MPI processes (int)
            - rank: Rank of current process (int)
            - parallel: Boolean indicating if running in parallel

    Cases:
        - MPI with multiple processes: (MPI.COMM_WORLD, size>1, rank, True)
        - MPI with single process: (MPI.COMM_WORLD, 1, 0, False)
        - Serial (no MPI): (None, 1, 0, False)

    Raises:
        RuntimeError: If launched with mpirun but mpi4py is not installed.
    """
    import os

    mpi_env_vars = [
        "OMPI_COMM_WORLD_SIZE",  # OpenMPI
        "PMI_SIZE",  # MPICH
        "PMIX_RANK",  # PMIX (MPICH/Intel)
        "MV2_COMM_WORLD_SIZE",  # MVAPICH2
    ]
    launched_with_mpi = any(var in os.environ for var in mpi_env_vars)

    if launched_with_mpi:
        try:
            from mpi4py import MPI
        except ImportError:
            raise RuntimeError("Script was launched with mpirun but mpi4py is not installed.")
        else:
            comm = MPI.COMM_WORLD
            size = comm.Get_size()
            rank = comm.Get_rank()
            parallel = size > 1
            return comm, size, rank, parallel
    else:
        return None, 1, 0, False


def check_MPI_tasks_count(comm, num_items: int, item_name: str = "items"):
    """
    Ensures the number of MPI tasks does not exceed the number of items.
    Safe to call in both parallel and serial contexts.

    Args:
        comm: MPI communicator (can be None, for serial execution)
        num_items: Total number of items to distribute
        item_name: Description of the items (for error message)

    Raises:
        ValueError: If the number of tasks exceeds the number of items
    """
    if comm is None:
        return

    size = comm.Get_size()
    rank = comm.Get_rank()

    if num_items < size:
        if rank == 0:
            raise ValueError(
                f"More tasks {size=} have been requested than {item_name} {num_items=}. "
                f"Please reduce the number of tasks."
            )
        else:
            exit()


def distribute_jobs(comm, jobs: list | np.ndarray, root: int = 0) -> list | np.ndarray:
    """
    Distribute a list of jobs (e.g. indices) among MPI ranks using np.array_split for even distribution.
    Safe to call in both parallel and serial contexts.

    Args:
        comm: MPI communicator (can be None for serial execution)
        jobs: list or array of jobs to distribute
        root: Root rank for scattering (default 0)

    Returns:
        list: Jobs assigned to the current rank, in the same format as the input (list or np.ndarray)
    """
    if comm is None:  # for serial execution
        return jobs

    size = comm.Get_size()
    rank = comm.Get_rank()

    jobs_to_scatter = None
    if rank == root:
        type_jobs = type(jobs)
        if isinstance(jobs, np.ndarray):
            restore_format_jobs = np.array
        elif isinstance(jobs, list):

            def restore_format_jobs(x):
                return x.tolist()
        else:
            raise ValueError(f"Invalid type for jobs, should be list or numpy.ndarray, but got {type_jobs}")

        # This handles uneven division automatically (e.g., 10 items, 3 ranks -> 4, 3, 3 or similar)
        chunks = np.array_split(jobs, size)
        # Convert chunks to lists to ensure serializability and consistent return type
        jobs_to_scatter = [restore_format_jobs(chunk) for chunk in chunks]

    # Scatter the chunks to all ranks
    my_jobs = comm.scatter(jobs_to_scatter, root=root)

    return my_jobs


def get_conf_range(rank, size, ntest, testrangetot) -> list[list[int]]:
    """
    DEPRECATED: Please use `distribute_jobs` instead.
    This function was used to manually split a range of jobs for MPI scattering.
    It is kept for backward compatibility but may be removed in future versions.

    To replace this function, use:
    ```python
    jobs = distribute_jobs(comm, testrangetot[:ntest])
    ```
    """
    if rank == 0:
        testrange = [[] for _ in range(size)]
        blocksize = int(ntest / float(size))
        #       print(ntest,blocksize)
        if isinstance(testrangetot, list):
            pass
        elif isinstance(testrangetot, np.ndarray):
            testrangetot = testrangetot.tolist()
        else:
            raise ValueError(
                f"Invalid type for testrangetot, should be list or numpy.ndarray, but got {type(testrangetot)}"
            )
        for i in range(size):
            if i == (size - 1):
                rem = ntest - (i + 1) * blocksize
                #               print(i,(i+1)*blocksize,rem)
                if rem < 0:
                    testrange[i] = testrangetot[i * blocksize : ntest]
                else:
                    testrange[i] = testrangetot[i * blocksize : (i + 1) * blocksize]
                    for j in range(rem):
                        testrange[j].append(testrangetot[(i + 1) * blocksize + j])
            else:
                testrange[i] = testrangetot[i * blocksize : (i + 1) * blocksize]
    #           print(i,len(testrange[i]))
    else:
        testrange = None

    return testrange


def do_fps(x, d=0, verbose: bool = False):
    """Perform Farthest Point Sampling selection"""
    if d == 0:
        d = len(x)
    n = len(x)
    iy = np.zeros(d, int)
    iy[0] = 0
    # Faster evaluation of Euclidean distance
    n2 = np.sum((x * np.conj(x)), axis=1)
    dl = n2 + n2[iy[0]] - 2 * np.real(np.dot(x, np.conj(x[iy[0]])))
    for i in range(1, d):
        if verbose:
            print("Doing ", i, " of ", d, " dist = ", max(dl))
        iy[i] = np.argmax(dl)
        nd = n2 + n2[iy[i]] - 2 * np.real(np.dot(x, np.conj(x[iy[i]])))
        dl = np.minimum(dl, nd)
    return iy


def rkhs_proj(kernel):
    "Compute RKHS projector from the given kernel function"

    inp = ParseConfig().parse_input()

    eva, eve = np.linalg.eigh(kernel)
    eva = eva[eva > inp.gpr.eigcut]
    eve = eve[:, -len(eva) :]
    V = np.dot(eve, np.diag(1.0 / np.sqrt(eva)))
    return V


ARGHELP_INDEX_STR = """Indexes to calculate, start from 0. Format: 1,3-5,7-10. \
Default is "all", which means all structures."""


def parse_index_str(index_str: str | Literal["all"]) -> tuple | None:
    """Parse index string, e.g. "1,3-5,7-10" -> (1,3,4,5,7,8,9,10)

    If index_str is "all", return None. (indicating all structures)
    If index_str is "1,3-5,7-10", return (1,3,4,5,7,8,9,10)
    """

    if index_str == "all":
        return None
    else:
        assert isinstance(index_str, str)
        indexes = []
        for s in index_str.split(","):  # e.g. ["1", "3-5", "7-10"]
            assert all([c.isdigit() or c == "-" for c in s]), f"Invalid index format: {s}"
            if "-" in s:
                assert s.count("-") == 1, f"Invalid index format: {s}"
                start, end = s.split("-")
                assert start.isdigit() and end.isdigit, f"Invalid index format: {s}"
                indexes.extend(range(int(start), int(end) + 1))
            elif s.isdigit():
                indexes.append(int(s))
            else:
                raise ValueError(
                    f"Invalid index format: {s}, should be digits or ranges joined by comma, e.g. 1,3-5,7-10"
                )
        return tuple(indexes)


def format_index_ranges(indexes: tuple | list | np.ndarray | None = None, verbose=False) -> str:
    """Format a list of indexes into a compact string representation of ranges.

    Args:
        indexes (tuple | list | np.ndarray | None): Integers to format into ranges.
            Duplicates are removed and sorted. Defaults to None.
        verbose (bool): If True, always returns the full range string. If False, returns
            a summary string when result exceeds 80 characters. Defaults to False.

    Returns:
        str: Compact string of indexes as ranges (e.g., "1-3,5-7,9"). Returns empty string
            if indexes is None or empty. Returns "[TLDR] {n} indexes" if verbose is False
            and result exceeds 80 characters.

    Example:
        >>> format_index_ranges([1, 2, 3, 5, 6, 7, 9])
        '1-3,5-7,9'
    """

    if (indexes is None) or (len(indexes) == 0):
        return ""

    import itertools

    indexes = sorted(set(int(i) for i in indexes))
    result = []

    for _, group in itertools.groupby(enumerate(indexes), lambda x: x[1] - x[0]):
        group = list(group)
        start, end = group[0][1], group[-1][1]
        result.append(str(start) if start == end else f"{start}-{end}")

    result_str = ",".join(result)

    if verbose or len(result_str) <= 80:
        return result_str
    else:
        return f"[TLDR] {len(indexes)} indexes"



def sort_grid_data(data: np.ndarray) -> np.ndarray:
    """Sort real space grid data
    The grid data is 2D array with 4 columns (x,y,z,value).
    Sort the grid data in the order of x, y, z.

    Args:
        data (np.ndarray): grid data, shape (n,4)

    Returns:
        np.ndarray: sorted grid data, shape (n,4)
    """
    assert data.ndim == 2
    assert data.shape[1] == 4
    data = data[np.lexsort((data[:, 2], data[:, 1], data[:, 0]))]  # last key is primary
    return data


def compute_Mcut(mode: str | list[int], Mspe_value: int, lmax_for_spe: int) -> dict[int, int]:
    """Return dict {lam: int} per the requested Mcut mode for one atomic species.

    Args:
        mode (str or list[int]): One of "fixed", "gaussian", or a list of per-lam basis sizes.
        Mspe_value (int): Total sparsified environments available for this species
            (upper bound; entries larger than this are clamped with a warning).
        lmax_for_spe (int): Max angular momentum for the species; result has keys 0..lmax_for_spe.
    """
    Mcut = {}
    if mode == "fixed":
        for lam in range(lmax_for_spe + 1):
            Mcut[lam] = Mspe_value
    elif mode == "gaussian":
        for lam in range(lmax_for_spe + 1):
            frac = np.exp(-0.05 * lam**2)
            Mcut[lam] = int(round(Mspe_value * frac))
    elif isinstance(mode, list):
        if len(mode) < lmax_for_spe + 1:
            raise ValueError(
                f"inp.gpr.Mcut list has length {len(mode)} but at least lmax+1={lmax_for_spe + 1} entries are required"
            )
        for lam in range(lmax_for_spe + 1):
            Mcut[lam] = min(mode[lam], Mspe_value)
    else:
        raise ValueError(f"Invalid Mcut mode: {mode!r}")
    return Mcut



def get_feats_projs(species: str, lmax: dict[str, int]):
    """Load training features vectors and RKHS projection matrices"""
    inp = ParseConfig().parse_input()
    Vmat = {}
    Mspe = {}
    power_env_sparse = {}
    sdir = os.path.join(inp.salted.saltedpath, f"equirepr_{inp.salted.saltedname}")
    features = h5py.File(os.path.join(sdir, f"FEAT_M-{inp.gpr.Menv}.h5"), "r")
    projectors = h5py.File(os.path.join(sdir, f"projector_M{inp.gpr.Menv}_zeta{inp.gpr.z}.h5"), "r")
    for spe in species:
        # determine Mspe and per-lam Mcut from the lam=0 descriptor
        Mspe[spe] = features["sparse_descriptors"][spe]["0"].shape[0]  # matrix shape: (Mspe[spe]*(2*lam+1), featsize)
        Mcut_spe = compute_Mcut(inp.gpr.Mcut, Mspe[spe], lmax[spe])
        for lam in range(lmax[spe] + 1):
            # load RKHS projectors
            Vmat[(lam, spe)] = projectors["projectors"][spe][str(lam)][:]
            # load sparse equivariant descriptors
            power_env_sparse[(lam, spe)] = features["sparse_descriptors"][spe][str(lam)][:]
            # precompute projection on RKHS if linear model
            if inp.gpr.z == 1:
                power_env_sparse[(lam, spe)] = np.dot(
                    Vmat[(lam, spe)].T, power_env_sparse[(lam, spe)][: (Mcut_spe[lam] * (2 * lam + 1))]
                )
    features.close()
    projectors.close()

    return Vmat, Mspe, power_env_sparse


def get_feats_projs_response(species, lmax):
    """Load training features vectors and RKHS projection matrices needed for the density response"""
    inp = ParseConfig().parse_input()

    Vmat = {}
    Mspe = {}

    sdir = os.path.join(inp.salted.saltedpath, f"equirepr_{inp.salted.saltedname}")

    projectors = h5py.File(
        os.path.join(sdir, f"projector-response_M{inp.gpr.Menv}_zeta{inp.gpr.z}.h5"),
        "r",
    )
    for spe in species:
        for lam in range(lmax[spe] + 1):
            # load RKHS projectors
            Vmat[(lam, spe)] = projectors["projectors"][spe][str(lam)][:]
    projectors.close()

    power_env_sparse = {}
    power_env_sparse_antisymm = {}
    features = h5py.File(os.path.join(sdir, f"FEAT_M-{inp.gpr.Menv}.h5"), "r")
    features_antisymm = h5py.File(os.path.join(sdir, f"FEAT_M-{inp.gpr.Menv}_antisymm.h5"), "r")
    for spe in species:
        lmaxx = lmax[spe] + 1
        for lam in range(lmaxx + 1):
            power_env_sparse[(lam, spe)] = features["sparse_descriptors"][spe][str(lam)][:]
            if lam == 0:
                Mspe[spe] = power_env_sparse[(lam, spe)].shape[0]
        for lam in range(1, lmaxx):
            power_env_sparse_antisymm[(lam, spe)] = features_antisymm["sparse_descriptors"][spe][str(lam)][:]
    features.close()

    return Vmat, Mspe, power_env_sparse, power_env_sparse_antisymm


def save_overlap(path: str, S: np.ndarray):
    #Save a symmetric overlap matrix storing only its lower triangle.
    
    assert S.ndim == 2 and S.shape[0] == S.shape[1] # must be a square matrix
    S = np.ascontiguousarray(S, dtype=np.float64)
    N = S.shape[0] # number of rows/columns
    header = {
        "descr": np.lib.format.dtype_to_descr(np.dtype(np.float64)), # dtype descriptor
        "fortran_order": False, # not Fortran order
        "shape": (N * (N + 1) // 2,), # shape of the packed lower triangle
    }
    with open(path, "wb") as f:
        np.lib.format.write_array_header_1_0(f, header) # write header
        f.writelines(S[i, : i + 1] for i in range(N)) # write lower triangle rows sequentially


def load_overlap(path: str, tile: int = 128) -> np.ndarray:
    # Load an overlap matrix as a full dense (N,N) array.

    with open(path, "rb") as f:
        version = np.lib.format.read_magic(f) # read magic number to determine format version
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(f) # read header for version 1.0
        else:
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(f) # read header for version 2.0
        if len(shape) == 2:
            return np.load(path)  # full matrix (older files, other codes)
        L = shape[0]
        N = (int(np.sqrt(8 * L + 1)) - 1) // 2 # compute N from L = N*(N+1)/2
        if len(shape) != 1 or dtype != np.float64 or N * (N + 1) // 2 != L:
            raise ValueError(f"{path}: shape {shape} and dtype {dtype} do not match a packed float64 overlap matrix")

        # read the lower triangle sequentially, each row straight into S
        S = np.empty((N, N))
        for i in range(N):
            if f.readinto(S[i, : i + 1]) != (i + 1) * 8:
                raise ValueError(f"{path}: file is truncated")

    # mirror lower triangle into the upper one, in small tiles that fit in cache
    for i0 in range(0, N, tile):
        i1 = min(i0 + tile, N) # compute the end index of the tile
        diag = S[i0:i1, i0:i1] # extract the diagonal tile
        diag[...] = np.tril(diag) + np.tril(diag, -1).T # mirror the diagonal tile
        for j0 in range(i1, N, tile): # for each tile in the upper triangle
            j1 = min(j0 + tile, N) # compute the end index of the tile
            S[i0:i1, j0:j1] = S[j0:j1, i0:i1].T # mirror the off-diagonal tile

    return S


class AttrDict:
    """Access dict keys as attributes

    The attr trick only works for nested dicts.
    One just needs to wrap the dict in an AttrDict object.

    Example:
    ```python
    d = {"a": 1, "b": {"c": 2, "d": {"e": 3}}}
    d = AttrDict(d)
    print(d.a)  # 1
    print(d.b.c)  # 2
    print(d.b.d.e)  # 3
    print(d.to_dict()["b"]["d"]["e"])  # 3
    ```
    """

    def __init__(self, d: dict):
        self._mydict = d

    def __repr__(self):
        def rec_repr(d: dict, offset=""):
            return "\n".join(
                [
                    (
                        offset + f"{k}: {repr(v)}"
                        if not isinstance(v, dict)
                        else offset + f"{k}:\n{rec_repr(v, offset + '  ')}"
                    )
                    for k, v in d.items()
                ]
            )

        return rec_repr(self._mydict, offset="")

    def __getattr__(self, name):
        assert name in self._mydict.keys(), f"{name} not in {self._mydict.keys()}"
        value = self._mydict[name]
        if isinstance(value, dict):
            return AttrDict(value)
        else:
            return value

    def to_dict(
        self,
    ):
        """get the original dict"""
        return self._mydict


PLACEHOLDER = "__PLACEHOLDER__"  # a unique placeholder for optional keys


class ParseConfig:
    """Input configuration file parser

    To use it, make sure an `inp.yaml` file exists in the current working directory,
    and simply run `ParseConfig().parse_input()`.

    In our context, "input file" equals to "confiuration file", refers to the SALTED input file named `inp.yaml`.
    """

    def __init__(self, _dev_inp_fpath: str | None = None):
        """Initialize configuration parser

        Args:
            _dev_inp_fpath (str | None, optional): Path to the input file. Defaults to None.
                Don't use this argument, it's for testing only!!!
        """
        if _dev_inp_fpath is None:
            self.inp_fpath = os.path.join(os.getcwd(), "inp.yaml")
        else:
            self.inp_fpath = _dev_inp_fpath
        assert os.path.exists(self.inp_fpath), (
            f"Missing compulsory input file. Expected input file path: {self.inp_fpath}"
        )

    def parse_input(self) -> AttrDict:
        """Parse input file
        Procedure:
        - get loader (for constructors and resolvers)
        - load yaml

        Returns:
            AttrDict: Parsed input file
        """
        with open(self.inp_fpath) as file:
            inp = yaml.load(file, Loader=self.get_loader())
        if inp is None:
            raise ValueError(f"Input file is empty, please check the input file at path {self.inp_fpath}")
        inp = self.check_input(inp)
        if inp["lr"]["enabled"]:  # Store outputs of the smooth fit in their own folders (equirepr_<saltedname>_lr, regrdir_<saltedname>_lr, ...)
            inp["salted"]["saltedname"] += "_lr"
        return AttrDict(inp)

    def check_input(self, inp: dict):
        """Check keys (required, optional, not allowed), and value types and ranges


        Format: (required, default value, value type, value extra check)

        About required:
            - True -> required
            - False -> optional, will fill in default value if not found
            - False + PLACEHOLDER -> optional in some cases, but required in others cases
            - (if the default value is $PLACEHOLDER, it means the key is optional for some cases, but required for others)

        About PLACEHOLDER:
            - If a key is optional in some cases, but required in others, the default value is set to PLACEHOLDER.
            - The extra value checking should consider the PLACEHOLDER value!

        About sparsify:
            - The config doesn't explicitly require the sparsify section, and ncut is 0 by default (don't sparsify).
        """

        rep_template = {
            "type": (
                True,
                None,
                str,
                lambda inp, val: val in ("rho", "V"),
            ),  # descriptor, rho -> SOAP, V -> LODE
            "rcut": (True, None, float, lambda inp, val: val > 0),  # cutoff radius
            "sig": (True, None, float, lambda inp, val: val > 0),  # Gaussian width
            "nrad": (
                True,
                None,
                int,
                lambda inp, val: val > 0,
            ),  # number of radial basis functions
            "nang": (
                True,
                None,
                int,
                lambda inp, val: val > 0,
            ),  # number of angular basis functions
            "neighspe": (
                True,
                None,
                list,
                lambda inp, val: (
                    all(isinstance(i, str) for i in val)
                    # and
                    # all(i in inp["system"]["species"] for i in val)  # species might be a subset of neighspe in Andrea's application
                ),
            ),  # list of neighbor species
        }
        inp_template = {  # NOQA
            "salted": {
                "saltedname": (True, None, str, None),  # salted workflow identifier
                "saltedpath": (
                    True,
                    None,
                    str,
                    check_path_exists,
                ),  # path to SALTED outputs / working directory
                "saltedtype": (
                    False,
                    "density",
                    str,
                    lambda inp, val: val in ("density", "density-response"),
                ),  # salted target
                "verbose": (False, False, bool, None),  # whether print verbose info
                "seed": (False, 3, int, None),  # random seed
            },
            "system": {
                "filename": (
                    True,
                    None,
                    str,
                    check_path_exists,
                ),  # path to geometry file (training set)
                "species": (
                    True,
                    None,
                    list,
                    lambda inp, val: all(isinstance(i, str) for i in val),
                ),  # list of species in all geometries
                "average": (
                    False,
                    True,
                    bool,
                    None,
                ),  # if bias the GPR by the average of predictions
                "average_scope": (
                    False,
                    "train",
                    str,
                    lambda inp, val: val in {"train", "all"},
                ),
            },
            "qm": {
                "path2qm": (
                    True,
                    None,
                    str,
                    check_path_exists,
                ),  # path to the QM calculation outputs
                "qmcode": (
                    True,
                    None,
                    str,
                    lambda inp, val: val.lower() in ("aims", "pyscf", "cp2k"),
                ),  # quantum mechanical code
                "dfmetric": (
                    False,
                    PLACEHOLDER,
                    str,
                    lambda inp, val: get_qmcode_checker("cp2k")(inp, val) and (val == PLACEHOLDER or val in ("identity", "coulomb")),
                ),  # density fitting metric, only for CP2K
                "dfbasis": (True, None, str, None),  # density fitting basis
                "dfbasis_file": (
                    False,
                    None,
                    (str, type(None)),
                    check_optional_path_exists,
                ),  # optional path to an external basis dataset yaml file
                #### below are optional, but required for some qmcode ####
                "qmbasis": (
                    False,
                    PLACEHOLDER,
                    str,
                    get_qmcode_checker("pyscf"),
                ),  # quantum mechanical basis, only for PySCF
                "functional": (
                    False,
                    PLACEHOLDER,
                    str,
                    get_qmcode_checker("pyscf"),
                ),  # quantum mechanical functional, only for PySCF
                "periodic": (
                    False,
                    PLACEHOLDER,
                    str,
                    get_qmcode_checker("cp2k"),
                ),  # periodic boundary conditions, only for CP2K
            },
            "prediction": {
                "filename": (
                    False,
                    PLACEHOLDER,
                    str,
                    check_path_exists,
                ),  # path to the prediction file
                "predname": (
                    False,
                    PLACEHOLDER,
                    str,
                    None,
                ),  # SALTED prediction identifier
                #### below are optional, but required for some qmcode ####
                "save_descriptor": (
                    False,
                    False,
                    bool,
                    None,
                ),  # whether saving the descriptor
                "predict_data": (
                    False,
                    PLACEHOLDER,
                    str,
                    check_path_exists,
                ),  # path to the prediction data by QM code, only for AIMS
                "alpha_only": (
                    False,
                    PLACEHOLDER,
                    bool,
                    check_conditions_alpha_only,
                ),  # for condition details, see the function docstring
            },
            "descriptor": {
                "rep1": rep_template,  # descriptor 1
                "rep2": rep_template,  # descriptor 2
                "sparsify": {
                    "nsamples": (
                        False,
                        100,
                        int,
                        lambda inp, val: val > 0,
                    ),  # number of samples for sparsifying feature channel
                    "ncut": (
                        False,
                        0,
                        int,
                        lambda inp, val: (val == 0) or (val > 0),
                    ),  # number of features to keep
                },
            },
            "lr": {  # long-range density fitting, CP2K only
                "enabled": (
                    False,
                    False,
                    bool,
                    check_lr_enabled,
                ),  # ML workflow on the LR fit (LR basis, coefficients_lr/, overlaps_lr/)
                "recipe": (
                    False,
                    "minimal",
                    str,
                    lambda inp, val: val in ("minimal", "accurate"),
                ),  # LR basis recipe
                "lmax": (
                    False,
                    None,
                    (dict, type(None)),
                    check_lr_lmax,
                ),  # per-species override of the recipe L_max, e.g. {O: 2}
                "nrad": (
                    False,
                    None,
                    (dict, type(None)),
                    check_lr_nrad,
                ),  # per-species override of the recipe widths per l, e.g. {O: [3, 2, 1]} or {O: 2}
                "dfbasis": (
                    False,
                    None,
                    (str, type(None)),
                    check_lr_dfbasis,
                ),  # LR basis name (default: derived from the recipe)
                "from_density": (
                    False,
                    None,
                    (str, type(None)),
                    check_optional_path_exists,
                ),  # folder of stored LR densities to fit instead of the cubes
                "write_cube": (False, False, bool, None),  # also write the stored LR densities as cube files
            },
            "gpr": {
                "z": (False, 2.0, float, lambda inp, val: val > 0),  # kernel exponent
                "Menv": (
                    True,
                    None,
                    int,
                    lambda inp, val: val > 0,
                ),  # number of sparsified atomic environments
                "Ntrain": (
                    True,
                    None,
                    int,
                    lambda inp, val: val > 0,
                ),  # size of the training set (rest is validation set)
                "trainfrac": (
                    False,
                    1.0,
                    float,
                    lambda inp, val: (val > 0) and (val <= 1.0),
                ),  # fraction of the training set used for training
                "regul": (
                    False,
                    1e-6,
                    float,
                    lambda inp, val: val > 0,
                ),  # regularisation parameter
                "eigcut": (
                    False,
                    1e-10,
                    float,
                    lambda inp, val: val > 0,
                ),  # eigenvalues cutoff
                "gradtol": (
                    False,
                    1e-5,
                    float,
                    lambda inp, val: val > 0,
                ),  # min gradient as stopping criterion for CG minimization
                "restart": (
                    False,
                    False,
                    bool,
                    lambda inp, val: isinstance(val, bool),
                ),  # if restart the minimization
                "trainsel": (
                    False,
                    "random",
                    str,
                    lambda inp, val: val in ("random", "sequential"),
                ),  # if shuffle the training set
                "sparse_algorithm": (
                    False,
                    "dense_blocks",
                    str,
                    lambda inp, val: val in ("dense", "omp_sparse", "numba", "dense_blocks"),
                ),
                "Mcut": (
                    False,
                    "fixed",
                    (str, list),
                    lambda inp, val: (
                        (isinstance(val, str) and val in ("fixed", "gaussian"))
                        or (
                            isinstance(val, list)
                            and len(val) > 0
                            and all(isinstance(x, int) and x > 0 for x in val)
                        )
                    ),
                ),
            },
        }

        def rec_apply_default_vals(
            _inp: dict, _inp_template: dict[str, dict | tuple], _prev_key: str
        ):
            """apply default values if optional parameters are not found"""

            """check if the keys in inp exist in inp_template"""
            for key, val in _inp.items():
                if key not in _inp_template.keys():
                    raise ValueError(f"Invalid input key: {_prev_key + key}. Please remove it from the input file.")
            """apply default values"""
            for key, val in _inp_template.items():
                if isinstance(val, dict):
                    """we can ignore a section if it's not required"""
                    if key not in _inp.keys():
                        _inp[key] = dict()  # make it an empty dict
                    _inp[key] = rec_apply_default_vals(
                        _inp[key], _inp_template[key], _prev_key + key + "."
                    )  # and apply default values
                elif isinstance(val, tuple):
                    (required, val_default, val_type, extra_check_func) = val
                    if key not in _inp.keys():
                        if required:
                            raise ValueError(f"Missing compulsory input key: {_prev_key + key} in the input file.")
                        else:
                            _inp[key] = val_default
                else:
                    raise ValueError(f"Invalid input template: {val}. Did you changed the template for parsing?")
            return _inp

        def rec_check_vals(_inp: dict, _inp_template: dict[str, dict | tuple], _prev_key: str):
            """check values' type and range"""
            for key, template in _inp_template.items():
                if isinstance(template, dict):
                    rec_check_vals(_inp[key], _inp_template[key], _prev_key + key + ".")
                elif isinstance(template, tuple):
                    val = _inp[key]
                    (required, val_default, val_type, extra_check_func) = _inp_template[key]
                    """
                    There are cases that a value is required for certain conditions,
                    so we always need to run extra_check_func
                    """
                    if (not isinstance(val, val_type)) and (
                        val != PLACEHOLDER
                    ):  # if is PLACEHOLDER, then don't check the type
                        raise ValueError(
                            f"Incorrect input value type: key={_prev_key + key}, value={val}, "
                            f"current value type is {type(val)}, but expected {val_type}"
                        )
                    if extra_check_func is not None:  # always run extra_check_func if not None
                        if not extra_check_func(inp, val):
                            if hasattr(extra_check_func, "parse_error_msg"):
                                parse_error_msg = extra_check_func.parse_error_msg
                            else:
                                parse_error_msg = ""
                            raise ValueError(
                                f"Input value failed its check: key={_prev_key + key}, value={val}. "
                                f"{parse_error_msg}"
                                f"Please check the required conditions."
                            )
                else:
                    raise ValueError(f"Invalid input template type: {template} of type {type(template)}")

        inp = rec_apply_default_vals(inp, inp_template, "")  # now inp has all the keys as in inp_template in all levels
        rec_check_vals(inp, inp_template, "")

        return inp

    def get_loader(self) -> yaml.SafeLoader:
        """Add constructors to the yaml.SafeLoader
        For details, see: https://pyyaml.org/wiki/PyYAMLDocumentation
        """
        loader = yaml.SafeLoader

        """for path concatenation, like !join_path [a, b, c] -> a/b/c"""

        def join_path(loader: yaml.SafeLoader, node: yaml.Node) -> str:
            seq = loader.construct_sequence(node)
            return os.path.join(*seq)

        loader.add_constructor("!join_path", join_path)

        """for scientific notation, like 1e-4 -> float(1e-4)"""
        pattern = re.compile(r"^-?[0-9]+(\.[0-9]*)?[eEdD][-+]?[0-9]+$")
        loader.add_implicit_resolver("!float_sci", pattern, list("-+0123456789"))  # NOQA

        def float_sci(loader, node):
            value = loader.construct_scalar(node)
            return float(value)

        loader.add_constructor("!float_sci", float_sci)
        return loader


def get_qmcode_checker(qmcode: str | list[str]) -> callable:
    """Factory that returns a checker function for a specific qmcode"""
    if isinstance(qmcode, str):
        qmcode = [qmcode]

    def checker(inp, val) -> bool:
        return ((inp["qm"]["qmcode"].lower() not in qmcode) and (val == PLACEHOLDER)) or (
            (inp["qm"]["qmcode"].lower() in qmcode) and (val != PLACEHOLDER)
        )

    checker.parse_error_msg = f"Value incompatible with qm.qmcode (expected one of: {qmcode})."
    return checker


def check_path_exists(_, path: str) -> bool:
    """Check if the path exists, the path should be either absolute or relative to the current working directory
    If the path is a placeholder, return True
    """
    if path == PLACEHOLDER:
        return True
    else:
        return os.path.exists(path)


check_path_exists.parse_error_msg = "Path (value) does not exist."


def check_optional_path_exists(_, path: str | None) -> bool:
    """Check an optional path field whose "unset" value is None.
    None (unset) is allowed; otherwise the path must exist.
    """
    return path is None or os.path.exists(path)


check_optional_path_exists.parse_error_msg = "Path (value) does not exist."


def check_lr_enabled(inp: dict, val: bool) -> bool:
    """lr.enabled: only for CP2K"""
    return (not val) or (inp["qm"]["qmcode"].lower() == "cp2k")


check_lr_enabled.parse_error_msg = "lr.enabled is only available for qm.qmcode = cp2k."


def check_lr_lmax(inp: dict, val: dict | None) -> bool:
    """lr.lmax: None, or {species: L_max} with species of system.species and integer L_max >= 0"""
    if val is None:
        return True
    return all(spe in inp["system"]["species"] for spe in val) and all(
        isinstance(v, int) and not isinstance(v, bool) and v >= 0 for v in val.values()
    )


check_lr_lmax.parse_error_msg = "Expected {species: L_max} with species from system.species and integer L_max >= 0."


def check_lr_nrad(inp: dict, val: dict | None) -> bool:
    """lr.nrad: None, or {species: n} / {species: [n_0, n_1, ...]} with integer numbers of widths >= 1"""
    if val is None:
        return True

    def ok(n):
        return isinstance(n, int) and not isinstance(n, bool) and n >= 1

    return all(spe in inp["system"]["species"] for spe in val) and all(
        ok(v) or (isinstance(v, list) and len(v) > 0 and all(ok(n) for n in v)) for v in val.values()
    )


check_lr_nrad.parse_error_msg = (
    "Expected {species: n} or {species: [n_0, n_1, ...]} with species from system.species and integers >= 1."
)


def check_lr_dfbasis(inp: dict, val: str | None) -> bool:
    """lr.dfbasis: the LR basis files are written to basis/, so the name must differ from qm.dfbasis"""
    return val is None or val != inp["qm"]["dfbasis"]


check_lr_dfbasis.parse_error_msg = "The LR basis name must differ from qm.dfbasis (its files are written to basis/)."


def check_conditions_alpha_only(inp: dict, val: bool) -> bool:
    """the val is required if and only if inp.salted.saltedtype = density-response and inp.qm.qmcode = cp2k"""
    if (inp["salted"]["saltedtype"] == "density-response") and (inp["qm"]["qmcode"].lower() == "cp2k"):
        # if the conditions are met, then the value should be specified. It cannot be a placeholder.
        if val == PLACEHOLDER:
            return False
        else:
            return True
    else:
        # if the conditions are not met, then the value should not be specified. It should be a placeholder.
        if val == PLACEHOLDER:
            return True
        else:
            return False


check_conditions_alpha_only.parse_error_msg = (
    "Value is required if and only if inp.salted.saltedtype=density-response"
    " and inp.qm.qmcode=cp2k. Otherwise, please don't specify it in the input file."
)


def test_inp():
    """test your `inp.yaml` file by trying to parse it"""
    cwd = os.getcwd()
    print(f"Current working directory: {cwd}")
    print(f"Try to parse the input file: {os.path.join(cwd, 'inp.yaml')}")
    inp = ParseConfig().parse_input()
    print(inp)
    print("Input file parsed successfully.")


class Irreps(tuple):
    """Handle irreducible representation arrays, like slices, multiplicities, etc."""

    def __new__(cls, irreps: str | list[int] | tuple[int]) -> "Irreps":
        """Create an Irreps object

        Args:
            irreps (str | list[int] | tuple[int]): irreps info
                - str, e.g. `1x0+2x1+3x2+3x3+2x4+1x5`
                    - multiplicities and l values joined by `x`
                - tuple[tuple[int]], e.g. ((1, 0), (2, 1), (3, 2), (3, 3), (2, 4), (1, 5),)
                    - each tuple is (multiplicity, l)
                - tuple[int], e.g. (0, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 5,)
                    - list of l values, the multiplicities are calculated automatically

        Notes:
            The internal representation is a tuple of tuples, each tuple is (multiplicity, l).
            e.g. ((1, 0), (2, 1), (3, 2), (3, 3), (2, 4), (1, 5),)

        Returns:
            Irreps object
        """
        if isinstance(irreps, str):
            irreps_info_split = tuple(sec.strip() for sec in irreps.split("+") if len(sec) > 0)  # ("1x0", "2x1", ...)
            mul_l_tuple = tuple(  # ((1, 0), (2, 1), ...)
                tuple(int(i.strip()) for i in sec.split("x")) for sec in irreps_info_split
            )
            return super().__new__(cls, mul_l_tuple)
        elif isinstance(irreps, list) or isinstance(irreps, tuple):
            if len(irreps) == 0:
                return super().__new__(cls, ())
            elif isinstance(irreps[0], tuple) or isinstance(irreps[0], list):
                assert all(
                    all(isinstance(i, int) for i in mul_l) and len(mul_l) == 2 and mul_l[0] >= 0 and mul_l[1] >= 0
                    for mul_l in irreps
                ), ValueError(f"Invalid irreps_info: {irreps}")
                return super().__new__(cls, tuple(tuple(mul_l) for mul_l in irreps))
            elif isinstance(irreps[0], int):
                assert all(isinstance(i, int) and i >= 0 for i in irreps), ValueError(
                    f"Invalid irreps format: {irreps}"
                )
                this_l_cnt, this_l = 1, irreps[0]
                mul_l_list: list[tuple[int, int]] = []
                for l in irreps[1:]:
                    if l == this_l:
                        this_l_cnt += 1
                    else:
                        mul_l_list.append((this_l_cnt, this_l))
                        this_l_cnt, this_l = 1, l
                mul_l_list.append((this_l_cnt, this_l))
                print(mul_l_list)
                return super().__new__(cls, tuple(mul_l_list))
            else:
                raise ValueError(f"Invalid irreps format: {irreps}")
        else:
            raise ValueError(f"Invalid irreps format: {irreps}")

    @property
    def dim(self):
        """total dimension / length by magnetic quantum number"""
        return sum(mul * (2 * l + 1) for mul, l in self)

    @property
    def num_irreps(self):
        """number of irreps, the sum of multiplicities of each l"""
        return sum(mul for mul, _ in self)

    @property
    def ls(self) -> tuple[int, ...]:
        """list of l values in the irreps"""
        return tuple(l for mul, l in self for _ in range(mul))

    @property
    def lmax(self) -> int:
        """maximum l in the irreps"""
        return max(tuple(l for _, l in self))

    def __repr__(self):
        return "+".join(f"{mul}x{l}" for mul, l in self)

    def __add__(self, other: "Irreps") -> "Irreps":
        return Irreps(super().__add__(other))

    def slices(self) -> tuple[slice, ...]:
        """return all the slices for each l"""
        if hasattr(self, "_slices"):
            return self._slices
        else:
            self._slices = []
            ls = self.ls
            l_m_nums = tuple(2 * l + 1 for l in ls)
            pointer = 0
            for m_num in l_m_nums:
                self._slices.append(slice(pointer, pointer + m_num))
                pointer += m_num
            assert pointer == self.dim
            self._slices = tuple(self._slices)
        return self._slices

    def slices_l(self, l: int) -> tuple[slice, ...]:
        """return all the slices for a specific l"""
        return tuple(sl for _l, sl in zip(self.ls, self.slices()) if l == _l)

    def simplify(self) -> "Irreps":
        """sort by l, and combine the same l"""
        uniq_ls = tuple(set(self.ls))
        mul_ls = tuple((self.ls.count(l), l) for l in uniq_ls)
        return Irreps(mul_ls)

    def sort(self) -> "Irreps":
        """sort by l, return the sorted Irreps and the permutation"""
        raise NotImplementedError
