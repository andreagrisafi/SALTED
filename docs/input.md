# Input Configuration

The file `inp.yaml` in the working directory is used to configure the input data for the model.
This file will be parsed by the `sys_utils.ParseConfig` as a dictionary.

## Input controlling file structure

This lists all possible inputs which can be listed in `inp.yaml`.
Some options may be omitted, in which case default values are chosen.
The `type` columns follow the Python typing conventions.
The `default` column lists if the variable is required or not (then it lists the default value).

For all the path-related variables, the path can be either a relative path or an absolute path.

### SALTED definition `inp.salted`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `saltedname` | `str` | **Required** | A label to identify a particular SALTED setup. |
| `saltedpath` | `str` | **Required** | Location of all files produced by SALTED. Either relative to the working directory or an absolute path. |
| `saltedtype` | `str` | `density` | Option for selecting the type of SALTED target (`density` or `density-response`) |
| `seed` | `int` | `3` | Random seed. Used in selecting the training set, and the configurations to use in feature sparsification.  |
| `verbose` | `bool` | `False` | Output verbosity. |

### System difinition `inp.system`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `filename` | `str` | **Required** | An extended-XYZ file consisting of input structures. |
| `species` | `list[str]` | **Required** | List of element species considered in the electron density expansion. |
| `average` | `bool` | `True` | Whether we use averaged coefficients to set a baseline for the density. Normally this should be true, unless a density difference is learned. |
| `average_scope` | `"train"` or `"all"` | `"train"` | With `inp.system.average` enabled, average the $l=0$ coefficients over the full `inp.gpr.Ntrain` training set. Use `"all"` to use all available structures for legacy results. |

### Information about QM training set generation `inp.qm`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `path2qm` | `str` | **Required** | Location of the quantum-mechanical training data. |
| `qmcode` | `Literal["aims"] \| Literal["cp2k"] \| Literal["pyscf"] \| Literal["qe"]` | **Required** | Ab initio software used to generate training data. |
| `dfbasis` | `str` | **Required** | A label for the auxiliary basis set used to expand the density. |
| `dfbasis_file` | `str` | Optional | Path to an external basis dataset yaml file holding `dfbasis`. If unset, the `basis_data.yaml` inside to the installed salted package is used. Mainly intended for testing purposes. |
| `qmbasis` | `str` | Required if `qmcode=pyscf` | Wavefunction basis set to use when generating the training data (only for PySCF). |
| `functional` | `str` | Required if `qmcode=pyscf` | DFT functional to use when generating the training data (only for PySCF). |
| `dfmetric` | `Literal["identity"] \| Literal["coulomb"]` | Required if `qmcode=cp2k` or `qe` | Metric used to perform cube-density fitting. `coulomb` enables the CP2K Hartree-energy diagnostic. |
| `periodic` | `Literal["0D"] \| Literal["2D"] \| Literal["3D"]` | Required if `qmcode=cp2k` or `qe` | Periodicity used for Gaussian-basis operations. |
| `pseudo_dir` | `str` | Required if `qmcode=qe` | Directory containing Quantum ESPRESSO UPF pseudopotentials. |
| `pseudopotentials` | `dict[str, str]` | Required if `qmcode=qe` | Mapping from each species to its UPF filename. |
| `ecutwfc` | `float` | Required if `qmcode=qe` | QE wavefunction cutoff in Ry. |
| `kpts` | `Literal["gamma"] \| list[int]` | Required if `qmcode=qe` | Gamma point or a three-integer Monkhorst-Pack grid. |
| `ecutrho` | `float` | `4 * ecutwfc` for QE basis construction | QE density cutoff in Ry. |
| `occupations` | `str` | QE default | QE occupation method. |
| `smearing` | `str` | `"gaussian"` when occupations are smeared | QE smearing method. |
| `degauss` | `float` | `0.01` when occupations are smeared | QE smearing width in Ry. |
| `nproc` | `int` | `1` | MPI ranks used for each QE executable invocation. |
| `pwx_command` | `str` | `"pw.x"` | QE SCF executable or command. |
| `ppx_command` | `str` | `"pp.x"` | QE postprocessing executable or command. |

### Rascaline atomic environment parameters `inp.descriptor.rep[n]`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `type` | `Literal["rho"] \| Literal["V"]` | **Required** | Representation type, `"rho"` for atomic density and `"V"` for atomic potential. |
| `rcut` | `float` | **Required** | Radial cutoff (Angstrom) of the structural representation. |
| `nrad` | `int` | **Required** | Number of radial functions to be used for the structural representation. |
| `nang` | `int` | **Required** | Maximum angular momentum to be used for the structural representation. |
| `sig` | `float` | **Required** | Gaussian function width (Angstrom) for atomic density and/or derived atomic potential. |
| `neighspe` | `list[str]` | **Required** | List of atomic species to be used for structural representation. |

### Feature sparsification parameters `inp.descriptor.sparsify`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `nsamples` | `int` | `100` | Number of structures to use for feature sparsification. |
| `ncut` | `int` | `0` | Sets maximum number of sparse (by FPS) descriptor features to retain. `0` for no sparsification. |

### Prediction variabls `inp.predict`

Remember to set `inp.predict` if one wants to predict densities.

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `filename` | `str` | Required if predict | An extended-XYZ file consisting of structures whose densities we wish to predict. |
| `predname` | `str` | Required if predict | A label to identify a particular set of predictions. |
| `predict_data` | `str` | Required if predict and `qmcode=aims` | Path to ab initio output for prediction, relative to path2qm. |
| `alpha_only` | `bool` | `False` | Whether to limit predictions to the subset of coefficients associated with the calculation of the polarizability tensor. Only usable in combintation with `saltedtype=density-response` and `qmcode=cp2k`. |

### ML (GPR) variables `inp.gpr`

| var name | type | default | usage |
| -:| :-: | :-: | :- |
| `z` | `float` | `2.0` | Kernel exponent $\zeta$. |
| `Menv` | `int` | **Required** | Number of reference environments. |
| `Ntrain` | `int` | **Required** | Number of training structures. |
| `trainfrac` | `float` | `1.0` | Training dataset fraction. Training dataset size is `Ntrain * trainfrac`. |
| `regul` | `float` | `1e-6` | Regularization parameter $\eta$. |
| `eigcut` | `float` | `1e-10` | Eigenvalues cutoff for RKHS projection. |
| `gradtol` | `float` | `1e-5` | Minimum gradient norm tolerance for CG minimization. |
| `restart` | `bool` | `False` | Whether to restart from previous minimization checkpoint. |
| `trainsel` | `Literal["sequential"] \| Literal["random"]` | `"random"` | Select the training set at random or sequentially from the entire dataset. |
| `sparse_algorithm` | `Literal["dense"] \| Literal["numba"] \| Literal["omp_sparse"] \| Literal["dense_blocks"]` | `"dense_blocks"` | The algorithm used by `hessian_matrix` to compute the Hessian matrices. This is a performance setting: all options give the same results, only speed and memory use differ.`"dense_blocks"` uses fast dense matrix products and adds the results directly into the regression matrix, it is usually the fastest option and needs the least memory on large systems (default, it falls back to `"numba"` if the RKHS vectors do not have the expected structure). `"numba"` uses JIT-compiled kernels and sparse products. `"omp_sparse"` uses OpenMP Fortran extensions (requires `make`, falls back to `"numba"` if unavailable). `"dense"` ignores sparsity and works with full matrices. |
| `Mcut` | `Literal["fixed"] \| Literal["gaussian"] \| list[int]` | `"fixed"` | Per-`lam` truncation of the sparsified atomic environments used as the RKHS basis. `"fixed"` keeps all `Menv` environments at every `lam`. `"gaussian"` uses `round(Menv * exp(-0.05 * lam**2))`. `list[int]` of length `>= max(lmax)+1` gives explicit per-`lam` counts. NB: all modes share the same on-disk storage cache layout; switching modes overwrites previously generated files. |

!!! note "Tuning the Numba cache budget for Hessian computation"
    When `sparse_algorithm: numba` is used, the L3 cache budget can be controlled via the environment variable `SALTED_NUMBA_CACHE_BYTES` (default: 32 MiB). For MPI runs, set it to approximately `total_L3 / ranks_per_node / 2`:
    ```bash
    export SALTED_NUMBA_CACHE_BYTES=$(( 512*1024*1024 / 16 / 2 ))  # 512 MiB L3, 16 ranks/node
    ```

---

## API

For details please check the source code.

::: salted.sys_utils.ParseConfig

<br> <!-- larger space -->

---
