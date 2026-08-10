import matplotlib.pyplot as plt
import numpy as np

# Your data
results = {
    'GAP(ζ=2)': 5.26,
    'GAP(ζ=1)': 5.11,
    'GAP(ζ=3)': 5.08,
    'GAP(ζ=4)': 5.07,
    'CIGIN': 255.77,
    'CIGIN\nbond lengths': 690.69,
    'MACE\n1 layer': 1364.08,
    'MACE\n2 layers': 2512.80,
    'MACE\n3 layers': 4635.55,
    'GAP\nall atoms': 9.78,
    'GAP\nbig dataset': 931.68
}

# Create figure with logarithmic scale (due to large range)
fig, ax = plt.subplots(figsize=(14, 8))

# Prepare data
methods = list(results.keys())
times = list(results.values())
colors = ['#2ecc71'] * 4 + ['#e74c3c'] * 2 + ['#3498db'] * 3 + ['#f39c12'] * 2

# Create bars
bars = ax.bar(methods, times, color=colors, edgecolor='black', linewidth=1.5)

# Use logarithmic scale on y-axis because values range from 5 to 4635
ax.set_yscale('log')

# Add value labels on top of bars
for bar, time in zip(bars, times):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height * 1.1,
            f'{time:.1f}', ha='center', va='bottom', fontsize=9, rotation=0)

# Labels and title
ax.set_ylabel('Time (seconds)', fontsize=12, fontweight='bold')
ax.set_xlabel('Method', fontsize=12, fontweight='bold')
ax.set_title('Computation Time Comparison: Different Methods', fontsize=14, fontweight='bold')

# Rotate x-axis labels for better readability
plt.xticks(rotation=45, ha='right', fontsize=10)

# Add grid for better readability
ax.grid(True, alpha=0.3, linestyle='--', which='both')
ax.set_axisbelow(True)

# Add a horizontal line at 1 second for reference (optional)
# ax.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='1 second reference')

# Add legend for method categories
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ecc71', label='GAP (different ζ)'),
    Patch(facecolor='#e74c3c', label='CIGIN variants'),
    Patch(facecolor='#3498db', label='MACE (different layers)'),
    Patch(facecolor='#f39c12', label='GAP variants')
]
ax.legend(handles=legend_elements, loc='upper left', fontsize=10)

# Adjust layout
plt.tight_layout()

# Save figure
plt.savefig('computation_time_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
