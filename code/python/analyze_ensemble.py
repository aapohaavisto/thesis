import os
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read


folder = "quip_tests_real"
test_file = "../data/schrodinger_quip.xyz"
ref_energy_key = "energy_exp"     # change if needed
gap_energy_key = "energy"         # GAP energy key
ref_atoms = read(test_file, ":")
ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
gap_energies=[]
for filename in os.listdir(folder):
    file_path = os.path.join(folder, filename)
    gap_atoms = read(file_path, ":")
    gap_energies.append(np.array([a.get_total_energy() for a in gap_atoms]))
means = []
vars_ = []
for i in range (0,len(ref_energies)):
    mean_sum = 0
    for a in range (0,len(gap_energies)):
        mean_sum += gap_energies[a][i]
    means.append(mean_sum/float(len(gap_energies)))
    variance_sum=0
    for a in range (0,len(gap_energies)):
        variance_sum += (gap_energies[a][i]-means[i])**2
    vars_.append(variance_sum/float(len(gap_energies)-1))

plt.figure(figsize=(6, 6))
plt.errorbar(ref_energies, means, yerr=vars_, fmt='o', color='blue', ecolor='red', capsize=5, label='Data')
plt.plot([ref_energies.min(), ref_energies.max()],
         [ref_energies.min(), ref_energies.max()],
         "k--", lw=1)
plt.xlabel("Reference energy")
plt.ylabel("GAP energy")
plt.grid(True)
plt.tight_layout()
plt.savefig("schrodinger")
plt.show()