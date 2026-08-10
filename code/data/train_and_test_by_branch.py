import numpy as np
import random
import os
import time
import subprocess
from ase.io import read, write
from ase.neighborlist import neighbor_list
import 

# -------------------------
# SETTINGS
# -------------------------
input_file = "database.xyz"
train_ratio = 0.9
cutoff = 1.8
random.seed(42)

# -------------------------
# UTILITIES
# -------------------------
def wait_for_file(filename, timeout=60):
    start = time.time()
    while not os.path.exists(filename):
        if time.time() - start > timeout:
            raise TimeoutError(f"{filename} not created")
        time.sleep(0.5)

def run_cmd(cmd):
    print("\nRunning:\n", cmd)
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        raise RuntimeError("Command failed")

# ------------------------
# MOLECULAR WEIGHT
# -------------------------
def mol_weight(atoms):
    return np.sum(atoms.get_masses())

# -------------------------
# BRANCHING (heavy atoms only)
# -------------------------
def branching_score(atoms):
    numbers = atoms.get_atomic_numbers()
    i, j = neighbor_list('ij', atoms, cutoff)

    degree = np.zeros(len(atoms), dtype=int)

    for a, b in zip(i, j):
        if numbers[a] != 1 and numbers[b] != 1:
            degree[a] += 1

    heavy = np.where(numbers != 1)[0]
    heavy_deg = degree[heavy]

    return np.sum(heavy_deg >= 3)

# -------------------------
# SPLIT INTO 3 BINS
# -------------------------
def split_into_bins(atoms_list, values):
    idx = np.argsort(values)
    atoms_sorted = [atoms_list[i] for i in idx]
    values_sorted = values[idx]

    n = len(atoms_list)

    bins_atoms = [
        atoms_sorted[:n//3],
        atoms_sorted[n//3:2*n//3],
        atoms_sorted[2*n//3:]
    ]

    bins_values = [
        values_sorted[:n//3],
        values_sorted[n//3:2*n//3],
        values_sorted[2*n//3:]
    ]

    return bins_atoms, bins_values

# -------------------------
# TRAIN/TEST SPLIT
# -------------------------
def split_train_test(bin_atoms):
    random.shuffle(bin_atoms)
    split = int(len(bin_atoms) * train_ratio)
    return bin_atoms[:split], bin_atoms[split:]

# -------------------------
# TRAIN + TEST GAP
# -------------------------
def train_and_test(train_file, test_file, prefix):

    gap_old = f"{prefix}_GAP_old.xml"
    gap_new = f"{prefix}_GAP_new.xml"

    # --- OLD ---
    cmd_old = f"""
    gap_fit_old energy_parameter_name=energy_exp do_copy_at_file=F sparse_separate_file=T \
    gp_file={gap_old} at_file={train_file} default_sigma={{0.008 0.04 0 0}} \
    gap={{soap_turbo l_max=4 alpha_max={{{{7 7 7 7 7 7 7 7 7 7}}}} \
    atom_sigma_r={{{{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}}}} \
    atom_sigma_t={{{{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}}}} \
    rcut_hard=5.0 radial_scaling=-0.5 rcut_soft=4.0 \
    central_weight={{{{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}}}} \
    sparse_method=cur_points zeta=1 delta=0.2 covariance_type=dot_product \
    species_Z={{{{6 8 1 17 7 53 16 15 9 35}}}} n_species=10 \
    central_index=1 n_sparse=10 add_species=F basis=poly3 \
    bonding_hard={{{{2.5 2.5 2.5 2.5 2.5 2.5 2.5 2.5 2.5 2.5}}}} \
    bonding_soft={{{{1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5 1.5}}}} }} e0=0
    """

    run_cmd(cmd_old)
    wait_for_file(gap_old)

    # --- NEW ---
    cmd_new = f"""
    gap_fit energy_parameter_name=energy_exp do_copy_at_file=F sparse_separate_file=T \
    gp_file={gap_new} at_file={train_file} default_sigma={{0.008 0.04 0 0}} \
    gap={{soap_turbo l_max=4 alpha_max={{{{7 7 7 7 7 7 7 7 7 7}}}} \
    atom_sigma_r={{{{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}}}} \
    atom_sigma_t={{{{0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5}}}} \
    rcut_hard=5.0 radial_scaling=-0.5 rcut_soft=4.0 \
    central_weight={{{{1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0 1.0}}}} \
    sparse_method=cur_points zeta=1 delta=0.2 covariance_type=dot_product \
    species_Z={{{{6 8 1 17 7 53 16 15 9 35}}}} n_species=10 \
    central_index=1 n_sparse=10 add_species=F basis=poly3 }} e0=0
    """

    run_cmd(cmd_new)
    wait_for_file(gap_new)

    # --- TEST ---
    run_cmd(f"quip E=T F=T atoms_filename={test_file} param_filename={gap_new} | grep AT | sed 's/AT//' > {prefix}_new.xyz")
    run_cmd(f"quip E=T F=T atoms_filename={test_file} param_filename={gap_old} | grep AT | sed 's/AT//' > {prefix}_old.xyz")

# -------------------------
# MAIN
# -------------------------
atoms_list = read(input_file, ":")

weights = np.array([mol_weight(a) for a in atoms_list])
branching = np.array([branching_score(a) for a in atoms_list])

# --- SPLIT BY WEIGHT ---
w_bins, w_vals = split_into_bins(atoms_list, weights)

# --- SPLIT BY BRANCHING ---
b_bins, b_vals = split_into_bins(atoms_list, branching)

# -------------------------
# PROCESS ALL
# -------------------------
for name, bins, vals in [
    ("weight", w_bins, w_vals),
    ("branch", b_bins, b_vals)
]:
    for i, (bin_atoms, bin_vals) in enumerate(zip(bins, vals)):

        print(f"\n{name.upper()} BIN {i}")
        print(f"  size: {len(bin_atoms)}")
        print(f"  range: {min(bin_vals)} – {max(bin_vals)}")

        train, test = split_train_test(bin_atoms)

        train_file = f"{name}_bin{i}_train.xyz"
        test_file  = f"{name}_bin{i}_test.xyz"

        write(train_file, train)
        write(test_file, test)

        train_and_test(train_file, test_file, f"{name}_bin{i}")

print("\nALL DONE 🚀")