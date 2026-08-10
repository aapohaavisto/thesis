from ase.io import read, write
from ase import Atoms
from ase.calculators.emt import EMT
from gpaw import GPAW,FermiDirac
import random

# Read all structures

structures = read("database.xyz", ":")


random.shuffle(structures)
percentage = 0.9

split_idx = int(percentage * len(structures))
train = structures[:split_idx]
test = structures[split_idx:]
#for atoms in train:
    #atoms.info["e_diff"] = atoms.info["energy_exp"]-atoms.info["hyd_energy(calc)"]

#for atoms in test:
    #atoms.info["e_diff"] = atoms.info["energy_exp"]-atoms.info["hyd_energy(calc)"]

symbols = [s for atoms in train for s in atoms.get_chemical_symbols()]

# Get unique elements in order of appearance
unique_elements = sorted(list(set(symbols)), key=lambda x: symbols.index(x))
print(unique_elements)


# Your existing dataset

# Isolated atoms
isolated_atoms = []
for i in unique_elements:
    isolated_atoms.append(Atoms(i, calculator =GPAW(mode='lcao', basis='dzp', xc='PBE', occupations=FermiDirac(0.01)), cell=[20,20,20], pbc=True))
#for i in isolated_atoms:
#   i.get_potential_energy()
#soap l_max=6 n_max=12 atom_sigma=0.5 cutoff=5.0 radial_scaling=-0.5 cutoff_transition_width=1.0 central_weight=1.0 n_sparse=8000 delta=0.2 covariance_type=dot_product zeta=4                            


# Append to dataset
#train = train + isolated_atoms

# Write to extended XYZ
write("train_old.xyz", train)
write("test_old.xyz", test)
for atoms in isolated_atoms:
    print(atoms.get_chemical_symbols())
print(f"Number of configurations in train.xyz: {len(train)}")
print(f"Number of configurations in test.xyz: {len(test)}")