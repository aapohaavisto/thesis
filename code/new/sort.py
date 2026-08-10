from ase.io import read, write
from ase import Atoms

# Read XYZ
all_molecules = read("database.xyz", index=":")

molecules_with_mass = [(atoms, sum(atom.mass for atom in atoms)) for atoms in all_molecules]
    
# Sort molecules by total mass descending
molecules_sorted = [atoms for atoms, mass in sorted(molecules_with_mass, key=lambda x: x[1], reverse=False)]

# Save
write("train_by_weight.xyz", molecules_sorted[:-50])
write("test_by_weight.xyz", molecules_sorted[-50:])

write("database_by_weight.xyz", molecules_sorted)