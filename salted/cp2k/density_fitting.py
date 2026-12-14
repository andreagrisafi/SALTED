import argparse
import glob
import os
import os.path as osp
import sys
import time

import numpy as np
from ase.io import read
from mpi4py import MPI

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
    get_atom_idx,
    read_system,
    save_overlap,
)

inp = ParseConfig().parse_input()
df_metric = inp.qm.dfmetric

# conf_start and conf_end as before, plus the debug filters of S (at most one), as in LR_density_fitting.py
parser = argparse.ArgumentParser(description="Density fitting of CP2K densities")
parser.add_argument("conf_start", type=int, help="first configuration, 0-based")
parser.add_argument("conf_end", type=int, help="last configuration, 0-based, included")
debug_filter = parser.add_mutually_exclusive_group()
debug_filter.add_argument("--eigcutoff", type=float, default=None, help="debug: drop eigenvectors of S with eigenvalue < eigcutoff before solving")
debug_filter.add_argument("--eigeta", type=float, default=None, help="debug: smooth filter, replace 1/lam by lam/(lam^2 + eigeta^2) in the inverse of S")
args = parser.parse_args()

conf_start = args.conf_start
conf_end = args.conf_end

comm, size, rank, parallel = detect_mpi()

if rank==0: print("Parallel run over", size, "tasks",flush=True)

if rank==0:

    dirpath = os.path.join(inp.salted.saltedpath, "coefficients")
    if not os.path.exists(dirpath):
        os.mkdir(dirpath)

    dirpath = os.path.join(inp.salted.saltedpath, "overlaps")
    if not os.path.exists(dirpath):
        os.mkdir(dirpath)

conf_list = np.arange(conf_start, conf_end + 1)

if parallel:
    comm.Barrier()
    check_MPI_tasks_count(comm, len(conf_list), "configurations")
    conf_range = distribute_jobs(comm, conf_list)
    print(f"Task {rank+1} handles the following configurations: {conf_range}", flush=True)
else:
    conf_range = conf_list

# Initialize SALTED
time_start = time.time()
species, lmax, nmax, lmax_max, nnmax, ndata, atomic_symbols, atomic_coords, natoms, natmax = read_system(inp.system.filename, inp.system.species, inp.qm.dfbasis)
atom_idx, natom_dict = get_atom_idx(ndata,natoms,species,atomic_symbols)
# Cell lengths of each configuration (bohr), from the geometry file (orthorhombic cells)
cell_lengths_xyz = [np.diag(np.asarray(structure.get_cell())) / bohr2angs for structure in read(inp.system.filename, ":", parallel=False)]

bdir = osp.join(inp.salted.saltedpath,"basis")
lmax_numba, nmax_numba, npgf, nbasis, alphas, contranorm = get_basis_set_info_numba(lmax, nmax, species, inp.qm.dfbasis, bdir)  
pseudocharge, rloc = read_local_pseudo(species, bdir)  

# PySCF setup and cutoffs
pyscf_data = setup_pyscf_species(species, lmax, nmax_numba, alphas, contranorm)
if df_metric =="identity":
    rcut_pairs = pair_cutoffs(species, lmax, alphas)
    #for spe1 in species:
    #    for spe2 in species:
    #        print(f'rcut({spe1}-{spe2})={rcut_pairs[(spe1, spe2)]}')
if df_metric == "coulomb":
    sigma_ewald = 2.0 / bohr2angs # 2 angstrom, hard-coded
    pyscf_ewald = setup_pyscf_ewald(species, lmax, nmax_numba, alphas, contranorm, sigma_ewald)
    rcut_pairs = {}
    for spe1 in species:
        for spe2 in species:
            rcut_pairs[(spe1, spe2)] = 4 * (sigma_ewald + sigma_ewald)
            #print(f'rcut({spe1}-{spe2})={rcut_pairs[(spe1, spe2)]}')

for iconf in conf_range:

    if inp.salted.verbose: print("conf:", iconf+1)

    # Compute coefs array size and number of electrons
    ntype = {}
    n_elec = 0.0
    for spe in species:
        ntype[spe] = 0
    for iat in range(natoms[iconf]):
        spe = atomic_symbols[iconf][iat]
        ntype[spe] += 1
        n_elec += pseudocharge[spe]
    ncoefs = 0
    for spe in species:
        ncoefs += nbasis[spe]*ntype[spe]

    # Read in electron density from cube files
    cubefile_pattern = os.path.join(inp.qm.path2qm, f"conf_{iconf+1}", "*ELECTRON_DENSITY-1_0.cube")
    with open(glob.glob(cubefile_pattern)[0], "r") as cubefile:
        # Header: 2 comment lines + origin line + 3 lattice lines + atom lines
        header = [cubefile.readline() for _ in range(6 + natoms[iconf])]
        line_ori, line_x, line_y, line_z = (header[i].split() for i in range(2, 6))
        nx = int(line_x[0])
        ny = int(line_y[0])
        nz = int(line_z[0])
        dr_cube = np.array([float(line_x[1]), float(line_y[2]), float(line_z[3])])
        origin = np.asarray(line_ori[1:4], dtype=float)
        npoints = nx * ny * nz
        if inp.salted.verbose: print("Number of grid points:", npoints)
        rho_KS = np.fromstring(cubefile.read().replace("-0.", " -0."), dtype=np.float64, sep=' ')

    dr = cell_lengths_xyz[iconf] / np.array([nx, ny, nz])
    if np.any(np.abs(dr_cube - dr) > 1e-5 * dr):
        print(f"ERROR: conf {iconf+1}: grid spacing of the density {dr_cube} bohr does not match the cell of {inp.system.filename} ({dr} bohr)!")
        sys.exit(0)
    dx, dy, dz = dr

    if rho_KS.size != npoints:
        print("ERROR: inconsistent number of grid points!")
        sys.exit(0)
        
    rho_KS = rho_KS.reshape((nx, ny, nz))
    volume = (nx*dx)*(ny*dy)*(nz*dz) 

    # Get cell
    cell = np.zeros((3,3))
    cell[0,0] = nx*dx
    cell[1,1] = ny*dy
    cell[2,2] = nz*dz

    # Generate sorted G-vectors for the half-space Z>0
    Gvec_half, knorm_vec, gidx = build_gvec((nx, ny, nz), dr, df_metric)
     
    # Compute density Fourier-components
    rho_KS_rec = np.fft.fftn(rho_KS).ravel()[gidx] * np.prod(dr)

    # Get flexible G-cutoffs for full primitive basis function representation
    gcuts = build_gcutoff(alphas, species, lmax, knorm_vec)

    if df_metric == "coulomb":
        # G-vector truncation based on omega
        gmax_ewald = 2.0 * np.pi / sigma_ewald
        gmax_ewald_idx = np.searchsorted(knorm_vec, gmax_ewald).astype(np.int64) # Index of the last G-vector below the cutoff

    # Compute partial-wave coefs as basis set fourier transform
    time_c = time.time()
    partial_wave_coefs_prim_re, partial_wave_coefs_prim_im = gto_rec_prim(lmax_numba, species, npgf, alphas, Gvec_half, gcuts) # Primitive basis set Fourier transform
    pwc_g0, pwc_spread = gto_rec_g0(natoms[iconf], atomic_symbols[iconf], lmax, nmax_numba, npgf, alphas, contranorm, ncoefs) # Monopole and spread
    if inp.salted.verbose: print("Time to compute primitive pw coeffs:", time.time()-time_c)

    # Compute primitive density projections <phi|O|rho> fully in reciprocal space with flexible G-cutoffs
    time_c = time.time()
    wp = get_w_prim(Gvec_half, natoms[iconf], atomic_coords[iconf], npgf, lmax_numba, atomic_symbols[iconf], partial_wave_coefs_prim_re, partial_wave_coefs_prim_im, volume, rho_KS_rec, df_metric, gcuts)
    # Contract projections
    C = build_contraction_matrix(natoms[iconf], atomic_symbols[iconf], lmax, nmax_numba, npgf, contranorm) 
    w = C.T @ wp
    if inp.salted.verbose: print("Time to build w:", time.time()-time_c)
   
    if df_metric == "identity":

        # Compute overlap matrix S_ij = <Phi_i|Phi_j> fully in real space using PySCF int2c routines 
        time_c = time.time()
        S = overlap_identity(cell, atomic_coords[iconf], atomic_symbols[iconf], nbasis, ncoefs, volume, pyscf_data, rcut_pairs)
        if inp.salted.verbose: print("Time to build S:", time.time()-time_c)
        
    elif df_metric == "coulomb":

        # Compute 2-center Coulomb integral matrix J_ij = <Phi_i|1/|r-r'||Phi_j> via Ewald sums 
        time_c = time.time()
        # Short-range term in real space with PySCF
        S_SR = overlap_coulomb_real(cell, atomic_coords[iconf], atomic_symbols[iconf], nbasis, ncoefs, volume, pyscf_data, pyscf_ewald, pwc_g0, pwc_spread, sigma_ewald, rcut_pairs)
        if inp.salted.verbose: print("Time to build S_SR:", time.time()-time_c)
        time_c = time.time()
        # Long-range term in reciprocal space
        partial_wave_coefs = gto_rec(lmax_numba, nmax_numba, nbasis, species, npgf, contranorm, alphas, Gvec_half, gmax_ewald_idx)
        partial_wave_coefs_ewald = gto_rec_ewald(lmax_numba, lmax_max, nmax_numba, nbasis, species, npgf, contranorm, alphas, Gvec_half, gmax_ewald_idx, sigma_ewald)
        if inp.salted.verbose: print("Time to compute G-truncated contracted pw coeffs:", time.time()-time_c)
        time_c = time.time()
        S_LR = overlap_coulomb_rec(Gvec_half, natoms[iconf], atomic_coords[iconf], nbasis, ncoefs, atomic_symbols[iconf], partial_wave_coefs, partial_wave_coefs_ewald, volume, gmax_ewald_idx, rank) 
        if inp.salted.verbose: print("Time to build S_LR:", time.time()-time_c)
        # Collect SR and LR terms 
        S = S_SR + S_LR 

    # Solve density-fitting linear system 
    time_c = time.time()
    q = 4.0 * np.pi * pwc_g0
    if args.eigcutoff is None and args.eigeta is None:
        Sinv = np.linalg.solve(S, np.column_stack([w, q]))
    elif args.eigeta is not None:
        # Debug: smooth filter, S^-1 ~ U diag(lam/(lam^2 + eta^2)) U^T, i.e. each 1/lam damped by lam^2/(lam^2 + eta^2)
        # (S itself is kept: saved and used for the energy)
        eigs, U = np.linalg.eigh(S)
        Sinv = U @ ((U.T @ np.column_stack([w, q])) * (eigs / (eigs**2 + args.eigeta**2))[:, np.newaxis])
        print(f"conf {iconf+1}: eigeta = {args.eigeta:.1e}", flush=True)
    else:
        # Debug: drop the eigenvectors of S with eigenvalue < eigcutoff
        # and solve with the pseudo-inverse of the filtered S, S^+ = U_k diag(1/lam_k) U_k^T
        eigs, U = np.linalg.eigh(S)
        keep = eigs >= args.eigcutoff
        n_dropped = int(np.sum(~keep))
        Uk = U[:, keep] # retained eigenvectors
        Sinv = Uk @ ((Uk.T @ np.column_stack([w, q])) / eigs[keep][:, np.newaxis])
        S = (Uk * eigs[keep]) @ Uk.T # filtered S = U_k diag(lam_k) U_k^T, saved and used below
        print(f"conf {iconf+1}: eigcutoff = {args.eigcutoff:.1e}, dropped {n_dropped} of {ncoefs} eigenvectors "
              f"(lam_min = {eigs[0]:.2e}, lam_min kept = {eigs[keep][0]:.2e})", flush=True)
    Sinv_w, Sinv_q = Sinv[:, 0], Sinv[:, 1]
    lagmult = (np.dot(q, Sinv_w) - n_elec) / np.dot(q, Sinv_q) # Lagrange multiplier
    c = Sinv_w - lagmult * Sinv_q # Fitted coefficients

    if inp.salted.verbose: print("Time to solve linear system:", time.time()-time_c)

    # Save data
    np.save(os.path.join(inp.salted.saltedpath, "coefficients", f"coefficients_conf{iconf}.npy"), c)
    save_overlap(os.path.join(inp.salted.saltedpath, "overlaps", f"overlap_conf{iconf}.npy"), S) # lower triangle only

    # Hartree energy calculation
    time_c = time.time()
    if df_metric == "coulomb":
        rho_n = get_rho_n([nx, ny, nz], dr, origin, natoms[iconf], atomic_coords[iconf], atomic_symbols[iconf], pseudocharge, rloc)
        rho_n_rec = np.fft.fftn(rho_n).ravel()[gidx] * np.prod(dr)
        e_hartree, e_ee, e_en, e_nn = compute_hartree_energy(c, S, atomic_coords[iconf], atomic_symbols[iconf], rho_n_rec, Gvec_half, knorm_vec, lmax_numba, npgf, partial_wave_coefs_prim_re, partial_wave_coefs_prim_im, C, gcuts, volume)        
        print(f"conf {iconf+1}: Hartree energy = {e_hartree:.8f} Ha", flush=True)
        if inp.salted.verbose: print(f"conf {iconf+1}: E_ee = {e_ee:.8f} Ha, E_en = {e_en:.8f} Ha, E_nn = {e_nn:.8f} Ha", flush=True)
        if inp.salted.verbose: print('Time to compute Hartree energy:', time.time() - time_c, flush=True)
    
time_end = time.time()
if inp.salted.verbose: print("Total density fitting time:", time_end-time_start, flush=True)
