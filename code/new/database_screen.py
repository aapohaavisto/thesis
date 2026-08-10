from ase.io import read
from collections import Counter
import matplotlib.pyplot as plt

# Read all structures
atoms_list = read("database.xyz", index=":")

structure_counter = Counter()
total_structures = len(atoms_list)

for atoms in atoms_list:
    unique_atoms = set(atoms.get_chemical_symbols())  # <-- key step
    structure_counter.update(unique_atoms)

# Convert to percentages
percentages = {
    atom: (count / total_structures) * 100
    for atom, count in structure_counter.items()
}

# Sort from most → least common
atoms_sorted = sorted(percentages, key=percentages.get, reverse=True)
values_sorted = [percentages[a] for a in atoms_sorted]

# Plot
plt.figure(figsize=(8,5))
plt.bar(atoms_sorted, values_sorted)
plt.xlabel("Atom type")
plt.ylabel("Structures containing atom (%)")
plt.title("Element Presence Across Structures")

# add labels
for i, v in enumerate(values_sorted):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center')

plt.ylim(0, 105)
plt.savefig("Percentages")
plt.show()
