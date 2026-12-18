import os
import sys
import numpy as np
import os.path as osp

from salted.sys_utils import ParseConfig, get_dfbasis_dirs, read_system

def averages_dir(inp):
    saltedpath = inp.salted.saltedpath
    if inp.system.average_scope == "all":
        _, _, cdir, _ = get_dfbasis_dirs(inp)
        return osp.join(saltedpath, cdir, "averages")
    return osp.join(
        saltedpath, f"regrdir_{inp.salted.saltedname}",
        f"averages_N{inp.gpr.Ntrain}",
    )


def load(inp):
    adir = averages_dir(inp)
    if inp.system.average_scope == "train" and not osp.exists(adir):
        raise FileNotFoundError(
            f"No density averages in {adir}. For models trained before average_scope "
            "existed, set system.average_scope: all."
        )
    return {spe: np.load(osp.join(adir, f"averages_{spe}.npy")) for spe in inp.system.species}


def build(trainrange=None):

    inp = ParseConfig().parse_input()

    spelist, lmax, nmax, llmax, nnmax, ndata, atomic_symbols, atomic_coords, natoms, natmax = read_system()
    _, _, cdir, _ = get_dfbasis_dirs(inp) # get the directory where the coefficients are stored

    if inp.system.average_scope == "all":
        trainrange = range(ndata)
    elif trainrange is None:
        trainrange = np.loadtxt(osp.join(
            inp.salted.saltedpath, f"regrdir_{inp.salted.saltedname}",
            f"training_set_N{inp.gpr.Ntrain}.txt",
        ), dtype=int, ndmin=1)

    avcoefs = {}
    nat_per_species = {}
    for spe in spelist:
        nat_per_species[spe] = 0
        avcoefs[spe] = np.zeros(nmax[(spe,0)],float)

    print("computing averages...")
    for iconf in sorted(trainrange):
        atoms = atomic_symbols[iconf]
        coefs = np.load(os.path.join(inp.salted.saltedpath, cdir, f"coefficients_conf{iconf}.npy"))
        i = 0
        for iat in range(natoms[iconf]):
            spe = atoms[iat]
            nat_per_species[spe] += 1
            for l in range(lmax[spe]+1):
                for n in range(nmax[(spe,l)]):
                    for im in range(2*l+1):
                        if l==0:
                           avcoefs[spe][n] += coefs[i]
                        i += 1

    adir = averages_dir(inp)
    os.makedirs(adir, exist_ok=True)

    for spe in spelist:
        avcoefs[spe] /= nat_per_species[spe]
        np.save(osp.join(adir, f"averages_{spe}.npy"), avcoefs[spe])

    return

if __name__ == "__main__":
    build()
