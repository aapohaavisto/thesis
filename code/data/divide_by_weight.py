import numpy as np
from ase.io import read, write
from ase.data import atomic_masses
import random

# -------------------------
# SETTINGS
# -------------------------
input_file = "database.xyz"
output_prefix = "dataset"
train_ratio = 0.9
random.seed(42)

# -------------------------
# LOAD DATA
# -------------------------
atoms_list = read(input_file, ":")

# -------------------------
# MOLECULAR WEIGHT FUNCTION
# -------------------------
def get_molecular_weight(atoms):
    return sum(atomic_masses[atom.number] for atom in atoms)

weights = np.array([get_molecular_weight(a) for a in atoms_list])

# -------------------------
# SORT + SPLIT INTO 3 BINS
# -------------------------
sorted_indices = np.argsort(weights)
sorted_atoms = [atoms_list[i] for i in sorted_indices]
sorted_weights = weights[sorted_indices]

n = len(sorted_atoms)
bins_atoms = [
    sorted_atoms[:n//3],
    sorted_atoms[n//3:2*n//3],
    sorted_atoms[2*n//3:]
]
bins_weights = [
    sorted_weights[:n//3],
    sorted_weights[n//3:2*n//3],
    sorted_weights[2*n//3:]
]

# -------------------------
# PROCESS EACH BIN
# -------------------------
for i, (bin_atoms, bin_weights) in enumerate(zip(bins_atoms, bins_weights)):
    bin_atoms = list(bin_atoms)
    bin_weights = np.array(bin_weights)

    # ---- PRINT STATS ----
    print(f"\nBin {i}")
    print(f"  Total structures: {len(bin_atoms)}")
    print(f"  Weight range: {bin_weights.min():.2f} – {bin_weights.max():.2f}")
    print(f"  Mean weight: {bin_weights.mean():.2f}")

    # ---- TRAIN / TEST SPLIT ----
    combined = list(zip(bin_atoms, bin_weights))
    random.shuffle(combined)
    bin_atoms, bin_weights = zip(*combined)

    split_idx = int(len(bin_atoms) * train_ratio)
    #train_set = bin_atoms[:split_idx]
    #test_set = bin_atoms[split_idx:]

    #print(f"  Train size: {len(train_set)}")
    #print(f"  Test size: {len(test_set)}")
    print(f"  Set size: {len(bin_atoms)}")

    # ---- SAVE ----
    #write(f"{output_prefix}_bin{i}_train.xyz", train_set)
    #write(f"{output_prefix}_bin{i}_test.xyz", test_set)
    write(f"{output_prefix}_bin{i}.xyz", bin_atoms)

print("\nDone.")