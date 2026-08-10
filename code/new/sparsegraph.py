import pickle
import numpy as np
import matplotlib.pyplot as plt

# Define methods (excluding uniform and uniq as they didn't work)
sparse_methods = ["file", "cur_covariance", "cur_points", "random", 
                  "pivot", "cluster", "kmeans", "covariance", "fuzzy", "different"]

# Load existing pickle files
mae_results = {}
std_results = {}

for method in sparse_methods:
    try:
        with open(f"mae_{method}.pkl", "rb") as f:
            data = pickle.load(f)
            # Handle nested structure if needed
            if method in data:
                mae_results[method] = data[method]
            else:
                mae_results[method] = data
        print(f"Loaded mae_{method}.pkl")
    except FileNotFoundError:
        print(f"Warning: mae_{method}.pkl not found")
    except Exception as e:
        print(f"Error loading mae_{method}.pkl: {e}")
    
    try:
        with open(f"std_{method}.pkl", "rb") as f:
            data = pickle.load(f)
            if method in data:
                std_results[method] = data[method]
            else:
                std_results[method] = data
        print(f"Loaded std_{method}.pkl")
    except FileNotFoundError:
        print(f"Warning: std_{method}.pkl not found")
    except Exception as e:
        print(f"Error loading std_{method}.pkl: {e}")

# Filter to only methods that have both MAE and STD data
valid_methods = [m for m in sparse_methods if m in mae_results and m in std_results]
print(f"\nValid methods with both MAE and STD: {valid_methods}")

if not valid_methods:
    print("No valid data found. Check your pickle files.")
    exit()

# Create the plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

colors = plt.cm.tab10(np.linspace(0, 1, len(valid_methods)))

# Subplot 1: MAE
for idx, method in enumerate(valid_methods):
    labels = list(mae_results[method].keys())
    values = list(mae_results[method].values())
    ax1.plot(labels, values, '-', label=f"{method}", 
             color=colors[idx], linewidth=1.5, marker='o', markersize=4)

ax1.set_xlabel('Number of sparse points')
ax1.set_ylabel('MAE (kcal/mol)')
ax1.set_title('Mean Absolute Error')
ax1.legend(loc='best', fontsize=7, ncol=2)
ax1.grid(True, alpha=0.3)

# Subplot 2: Mean variance (STD)
for idx, method in enumerate(valid_methods):
    labels = list(std_results[method].keys())
    std_vals = list(std_results[method].values())
    # Handle if values are lists
    std_means = [np.mean(v) if isinstance(v, (list, np.ndarray)) else v for v in std_vals]
    ax2.plot(labels, std_means, '-', label=f"{method}", 
             color=colors[idx], linewidth=1.5, marker='s', markersize=4)

ax2.set_xlabel('Number of sparse points')
ax2.set_ylabel('Mean variance (kcal/mol)²')
ax2.set_title('Prediction Variance')
ax2.legend(loc='best', fontsize=7, ncol=2)
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("sparse_compare_full.png", dpi=300)
plt.show()

# Print summary
print("\n" + "="*60)
print("SUMMARY OF RESULTS")
print("="*60)

for method in valid_methods:
    labels = list(mae_results[method].keys())
    values = list(mae_results[method].values())
    if labels and values:
        max_points = labels[-1]
        final_mae = values[-1]
        print(f"{method:20s}: MAE = {final_mae:.4f} kcal/mol at {max_points} points")

# Find best method
if valid_methods:
    best_method = min(valid_methods, key=lambda m: list(mae_results[m].values())[-1])
    best_mae = list(mae_results[best_method].values())[-1]
    print(f"\nBest method: {best_method} with MAE = {best_mae:.4f} kcal/mol")
