from ase.io import read, write

# Input / output files
input_xyz = "database.xyz"
output_xyz = "database_no_Br.xyz"

# Read all configurations
structures = read(input_xyz, index=":")

filtered = []

for atoms in structures:
    symbols = atoms.get_chemical_symbols()
    if "Br" not in symbols:
        filtered.append(atoms)

# Write filtered database
write(output_xyz, filtered)

print(f"Original structures: {len(structures)}")
print(f"Structures without Br: {len(filtered)}")

