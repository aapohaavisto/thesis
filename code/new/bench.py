import matplotlib.pyplot as plt
import numpy as np

categories = ['GAP', 'GAP, descriptors on all atoms', 'GAP, QM9 dataset', 
              'CIGIN', 'CIGIN, bond lengths included', 'MACE, 1 layer', 
              'MACE, 2 layers', 'MACE, 3 layers']
times = [5.263, 9.780, 931.676, 255.765, 690.685, 1364.077, 2512.804, 4635.548]

plt.figure(figsize=(18, 12))

# Create bars
bars = plt.bar(categories, times, color='steelblue', edgecolor='black', linewidth=0.8)

# Add value labels
for bar, time in zip(bars, times):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
             f'{time:.1f}s', ha='center', va='bottom', fontsize=25, rotation=0)

# Use logarithmic scale for y-axis
plt.yscale('log')

plt.ylabel('CPU Time (seconds)', fontsize=32, fontweight='bold')
plt.xlabel('Method', fontsize=32, fontweight='bold')
plt.title('CPU Time Comparison of Different Methods', fontsize=32, fontweight='bold')

plt.xticks(rotation=45, ha='right', fontsize=25)
plt.yticks(fontsize = 25)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig('bench')
plt.show()