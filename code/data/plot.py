import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

def analyzeOne(quip_file1, quip_file2, test_file, ref_energy_key):
    print("Analyzing file:" + test_file)

    gap_energy_key = "energy"

    # Load reference
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])

    # Wait + load GAP predictions
    gap1_atoms = read(quip_file1, ":")
    gap1_energies = np.array([a.get_total_energy() for a in gap1_atoms])

    gap2_atoms = read(quip_file2, ":")
    gap2_energies = np.array([a.get_total_energy() for a in gap2_atoms])

    # Compute errors
    errors1 = gap1_energies - ref_energies
    mask1 = ~np.isnan(errors1)
    errors1 = errors1[mask1]
    ref_energies = ref_energies[mask1]
    gap1_energies = gap1_energies[mask1]

    mae1 = np.mean(np.abs(errors1))

    errors2 = gap2_energies - ref_energies
    mask2 = ~np.isnan(errors2)
    errors2 = errors2[mask2]
    ref_energies = ref_energies[mask2]
    gap2_energies = gap2_energies[mask2]

    mae2 = np.mean(np.abs(errors2))

    # 🔹 Plot
    plt.figure()

    # Scatter plot
    plt.scatter(ref_energies, gap1_energies, label=f"connectivity, MAE= {mae1:.4f}")
    plt.scatter(ref_energies, gap2_energies, label=f"no connectivity, MAE= {mae2:.4f}")

    # x = y line
    min_e = min(ref_energies.min(), gap1_energies.min())
    max_e = max(ref_energies.max(), gap1_energies.max())
    plt.plot([min_e, max_e], [min_e, max_e], linestyle='--')

    # Labels
    plt.xlabel("Reference Energy")
    plt.ylabel("GAP Energy")

    # Title with MAE
    plt.title(f"Light molecules")
    plt.legend()
    plt.savefig("Connectivity_test_weight_0")
    plt.show()


    return mae1, mae2

analyzeOne("weight_bin0_old.xyz", "weight_bin0_new.xyz", "weight_bin0_new.xyz", "energy_exp")