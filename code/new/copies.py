import numpy as np
from ase.io import read, write
import math

def duplicate_by_energy_difference(input_file, output_file, scaling_factor=1.0, max_copies=None):
    """
    Duplicate structures in an XYZ file based on their e_diff value.
    The further from 0, the more copies.
    
    Parameters:
    -----------
    input_file : str
        Path to input XYZ file
    output_file : str
        Path to output XYZ file
    scaling_factor : float
        Controls how aggressively to duplicate (higher = more copies)
    max_copies : int or None
        Maximum number of copies for any structure (None = no limit)
    """
    
    # Read all structures
    atoms_list = read(input_file, index=":")
    
    # Extract e_diff values
    e_diffs = []
    valid_indices = []
    
    for i, atoms in enumerate(atoms_list):
        if 'e_diff' in atoms.info:
            e_diff = atoms.info['e_diff']
            e_diffs.append(e_diff)
            valid_indices.append(i)
        else:
            print(f"Warning: Structure {i} has no 'e_diff' key, skipping")
    
    if not e_diffs:
        raise ValueError("No structures with 'e_diff' found in file")
    
    # Calculate absolute e_diff values
    abs_e_diffs = np.abs(e_diffs)
    
    # Calculate number of copies based on absolute e_diff
    # Normalize to [0, 1] range
    min_abs = min(abs_e_diffs)
    max_abs = max(abs_e_diffs)
    
    if max_abs == min_abs:
        # All values are the same
        weights = np.ones(len(abs_e_diffs))
    else:
        # Normalize between 0 and 1
        weights = (abs_e_diffs - min_abs) / (max_abs - min_abs)
    
    # Apply scaling factor (e.g., scaling_factor=5 means max copies = 5 * max_weight)
    copies = np.ceil(weights * scaling_factor + 1).astype(int)  # At least 1 copy
    
    if max_copies is not None:
        copies = np.minimum(copies, max_copies)
    
    # Print duplication statistics
    print(f"\nDuplication Statistics:")
    print(f"Total original structures: {len(valid_indices)}")
    print(f"e_diff range: [{min(e_diffs):.3f}, {max(e_diffs):.3f}]")
    print(f"Absolute e_diff range: [{min_abs:.3f}, {max_abs:.3f}]")
    print(f"Copy counts: min={min(copies)}, max={max(copies)}, total={sum(copies)}")
    print(f"\nCopy distribution:")
    
    # Sort by e_diff for better visualization
    sorted_data = sorted(zip(e_diffs, copies), key=lambda x: abs(x[0]))
    for e_diff, count in sorted_data[:10]:  # Show first 10
        print(f"  e_diff = {e_diff:8.3f} -> {count} copies")
    if len(sorted_data) > 10:
        print(f"  ... and {len(sorted_data)-10} more structures")
    
    # Create duplicated list
    duplicated_atoms = []
    for i, (idx, atoms) in enumerate(zip(valid_indices, atoms_list)):
        for _ in range(copies[i]):
            # Create a copy to avoid reference issues
            new_atoms = atoms.copy()
            # Optionally add metadata about duplication
            new_atoms.info['original_index'] = idx
            new_atoms.info['copy_number'] = _ + 1
            new_atoms.info['e_diff'] = e_diffs[i]  # Preserve original e_diff
            duplicated_atoms.append(new_atoms)
    
    # Write to new file
    write(output_file, duplicated_atoms)
    print(f"\nWritten {len(duplicated_atoms)} structures to {output_file}")
    
    return duplicated_atoms

def duplicate_by_energy_difference_weighted(input_file, output_file, target_total=None):
    """
    Alternative: Scale copies so total number of structures reaches target_total.
    
    Parameters:
    -----------
    input_file : str
        Path to input XYZ file
    output_file : str
        Path to output XYZ file
    target_total : int or None
        Desired total number of structures after duplication
    """
    
    # Read all structures
    atoms_list = read(input_file, index=":")
    
    # Extract e_diff values
    e_diffs = []
    valid_indices = []
    
    for i, atoms in enumerate(atoms_list):
        if 'e_diff' in atoms.info:
            e_diffs.append(atoms.info['e_diff'])
            valid_indices.append(i)
    
    if not e_diffs:
        raise ValueError("No structures with 'e_diff' found in file")
    
    abs_e_diffs = np.abs(e_diffs)
    
    if target_total is not None:
        # Calculate weights proportional to absolute e_diff
        weights = abs_e_diffs / np.sum(abs_e_diffs)
        
        # Calculate copies to achieve target total
        copies = np.round(weights * target_total).astype(int)
        
        # Ensure at least 1 copy for each
        copies = np.maximum(copies, 1)
        
        # Adjust if total is different from target
        current_total = sum(copies)
        if current_total != target_total:
            # Add/remove copies from largest weights
            diff = target_total - current_total
            indices_sorted = np.argsort(weights)[::-1]
            for i in range(abs(diff)):
                idx = indices_sorted[i % len(indices_sorted)]
                copies[idx] += 1 if diff > 0 else -1
                copies[idx] = max(copies[idx], 1)
    else:
        # Default: scale so max copies = 10
        max_abs = max(abs_e_diffs)
        min_abs = min(abs_e_diffs)
        if max_abs > min_abs:
            copies = np.ceil(abs_e_diffs / max_abs * 10).astype(int)
        else:
            copies = np.ones(len(abs_e_diffs), dtype=int)
    
    # Create duplicated list
    duplicated_atoms = []
    for idx, atoms in zip(valid_indices, [atoms_list[i] for i in valid_indices]):
        for _ in range(copies[idx]):
            duplicated_atoms.append(atoms.copy())
    
    write(output_file, duplicated_atoms)
    print(f"Written {len(duplicated_atoms)} structures to {output_file}")
    
    return duplicated_atoms

# Example usage
if __name__ == "__main__":
    # Method 1: With scaling factor
    duplicate_by_energy_difference(
        input_file="train.xyz",
        output_file="train_duplicated.xyz",
        scaling_factor=10,  # Structures with max |e_diff| get ~10 copies
        max_copies=20       # Cap at 20 copies maximum
    )
    
    # Method 2: Target specific total number of structures
    # duplicate_by_energy_difference_weighted(
    #     input_file="train.xyz",
    #     output_file="train_duplicated.xyz",
    #     target_total=10000
    # )