from ase.io import read
from collections import Counter
import os

def compare_subsets_with_full_training():
    """Compare each subset with the full train.xyz file"""
    
    print("="*80)
    print("COMPARING SUBSETS WITH FULL TRAINING FILE (train.xyz)")
    print("="*80)
    
    # Check if train.xyz exists
    if not os.path.exists("train.xyz"):
        print("Error: train.xyz not found!")
        return
    
    # Read full training file
    print("\n1. Reading full training file: train.xyz")
    full_configs = read("train.xyz", index=":")
    full_formulas = [atoms.get_chemical_formula() for atoms in full_configs]
    full_counts = Counter(full_formulas)
    
    print(f"   Total configurations: {len(full_configs)}")
    print(f"   Unique molecules: {len(full_counts)}")
    print(f"   Most common molecule: {full_counts.most_common(1)[0] if full_counts else 'None'}")
    
    # Get all subset files
    subset_files = []
    for i in range(10):
        subset_file = f"./subsets/train_subset_{i}.xyz"
        if os.path.exists(subset_file):
            subset_files.append((i, subset_file))
        else:
            print(f"   Subset {i}: File not found!")
    
    if not subset_files:
        print("\nNo subset files found! Please run partition first.")
        return
    
    print("\n" + "="*80)
    print("2. ANALYZING EACH SUBSET")
    print("="*80)
    
    results = {}
    
    for idx, file_path in subset_files:
        print(f"\n--- Subset {idx} ---")
        
        # Read subset
        subset_configs = read(file_path, index=":")
        subset_formulas = [atoms.get_chemical_formula() for atoms in subset_configs]
        subset_counts = Counter(subset_formulas)
        
        print(f"   Total configurations: {len(subset_configs)}")
        print(f"   Unique molecules: {len(subset_counts)}")
        print(f"   Most common: {subset_counts.most_common(1)[0] if subset_counts else 'None'}")
        
        # Calculate overlap with full set
        full_set = set(full_formulas)
        subset_set = set(subset_formulas)
        
        molecules_in_full_not_in_subset = full_set - subset_set
        molecules_in_subset_not_in_full = subset_set - full_set
        
        print(f"   Molecules missing from full set: {len(molecules_in_subset_not_in_full)}")
        print(f"   Molecules from full set missing: {len(molecules_in_full_not_in_subset)}")
        
        # Calculate Jaccard similarity (set overlap)
        intersection = len(full_set & subset_set)
        union = len(full_set | subset_set)
        jaccard = intersection / union if union > 0 else 0
        
        print(f"   Jaccard similarity (molecule types): {jaccard:.3f}")
        
        # Check if subset contains all molecule types from full set
        if molecules_in_full_not_in_subset:
            print(f"   ⚠️  Missing {len(molecules_in_full_not_in_subset)} molecule types from full set")
            if len(molecules_in_full_not_in_subset) <= 5:
                print(f"      Missing: {molecules_in_full_not_in_subset}")
        else:
            print(f"   ✓ Contains ALL molecule types from full set")
        
        # Check if subset has extra molecules not in full set
        if molecules_in_subset_not_in_full:
            print(f"   ⚠️  Has {len(molecules_in_subset_not_in_full)} molecule types not in full set")
            if len(molecules_in_subset_not_in_full) <= 5:
                print(f"      Extra: {molecules_in_subset_not_in_full}")
        
        # Store results
        results[idx] = {
            'n_frames': len(subset_configs),
            'unique_molecules': len(subset_counts),
            'formula_counts': dict(subset_counts),
            'jaccard_similarity': jaccard,
            'missing_molecules': molecules_in_full_not_in_subset,
            'extra_molecules': molecules_in_subset_not_in_full
        }
    
    # Compare across subsets
    print("\n" + "="*80)
    print("3. CROSS-SUBSET COMPARISON")
    print("="*80)
    
    # Check if all subsets have the same molecule distribution
    first_subset = list(results.keys())[0]
    reference_formulas = set(results[first_subset]['formula_counts'].keys())
    
    all_same_composition = True
    for idx, data in results.items():
        current_formulas = set(data['formula_counts'].keys())
        if current_formulas != reference_formulas:
            all_same_composition = False
            print(f"\n   Subset {idx} has DIFFERENT molecule composition than Subset {first_subset}")
            
            # Show differences
            only_in_ref = reference_formulas - current_formulas
            only_in_current = current_formulas - reference_formulas
            
            if only_in_ref:
                print(f"     Missing from Subset {idx}: {only_in_ref if len(only_in_ref) <= 10 else list(only_in_ref)[:10]}")
            if only_in_current:
                print(f"     Extra in Subset {idx}: {only_in_current if len(only_in_current) <= 10 else list(only_in_current)[:10]}")
    
    if all_same_composition:
        print("\n   ✓ ALL subsets have the SAME molecule composition!")
    else:
        print("\n   ✗ Subsets have DIFFERENT molecule compositions")
    
    # Summary table
    print("\n" + "="*80)
    print("4. SUMMARY TABLE")
    print("="*80)
    print(f"{'Subset':<8} {'Frames':<10} {'Unique Mols':<12} {'Jaccard':<10} {'Matches Full?':<15}")
    print("-"*80)
    
    for idx in sorted(results.keys()):
        data = results[idx]
        matches_full = data['missing_molecules'] == set()
        match_str = "✓ Yes" if matches_full else "✗ No"
        print(f"{idx:<8} {data['n_frames']:<10} {data['unique_molecules']:<12} {data['jaccard_similarity']:<10.3f} {match_str:<15}")
    
    # Check for 100% case expectation
    print("\n" + "="*80)
    print("5. VERIFICATION FOR 100% BOOTSTRAP")
    print("="*80)
    
    # Check if all subsets have the same number of frames as full set
    full_size = len(full_configs)
    all_same_size = all(data['n_frames'] == full_size for data in results.values())
    
    if all_same_size:
        print(f"✓ All subsets have {full_size} frames (same as train.xyz)")
    else:
        print(f"✗ Subsets have different sizes than train.xyz ({full_size} frames)")
        for idx, data in results.items():
            if data['n_frames'] != full_size:
                print(f"   Subset {idx}: {data['n_frames']} frames")
    
    # Check if all subsets contain all molecule types
    all_contain_all = all(data['missing_molecules'] == set() for data in results.values())
    
    if all_contain_all:
        print("✓ All subsets contain ALL molecule types from train.xyz")
    else:
        print("✗ Some subsets are missing molecule types from train.xyz")
    
    if all_same_size and all_contain_all and all_same_composition:
        print("\n✅ For 100% bootstrap, all subsets are IDENTICAL to train.xyz")
        print("   (This would produce zero STD across models)")
    else:
        print("\n⚠️  Subsets are NOT identical to train.xyz")
        print("   This explains why STD is not zero for 100% bootstrap")
    
    return results

def quick_check_molecule_distribution():
    """Quick check of the molecule distribution across subsets"""
    
    print("\n" + "="*80)
    print("QUICK CHECK: Most Common Molecule (C4H3IN2O2) Distribution")
    print("="*80)
    
    # Check original
    full_configs = read("train.xyz", index=":")
    full_formulas = [atoms.get_chemical_formula() for atoms in full_configs]
    full_count = full_formulas.count('C4H3IN2O2')
    full_pct = full_count / len(full_configs) * 100
    
    print(f"\nOriginal train.xyz:")
    print(f"  C4H3IN2O2 count: {full_count} / {len(full_configs)} ({full_pct:.1f}%)")
    
    # Check subsets
    print(f"\nSubsets:")
    for i in range(10):
        subset_file = f"./subsets/train_subset_{i}.xyz"
        if os.path.exists(subset_file):
            subset_configs = read(subset_file, index=":")
            subset_formulas = [atoms.get_chemical_formula() for atoms in subset_configs]
            subset_count = subset_formulas.count('C4H3IN2O2')
            subset_pct = subset_count / len(subset_configs) * 100
            
            # Calculate difference from original
            diff = subset_pct - full_pct
            
            print(f"  Subset {i}: {subset_count} / {len(subset_configs)} ({subset_pct:.1f}%) | diff: {diff:+.1f}%")
    
    print("\n" + "="*80)
    print("NOTE: With bootstrap sampling (with replacement), variation is expected.")
    print("For zero STD at 100%, use sampling WITHOUT replacement.")

# Run the comparison
if __name__ == "__main__":
    results = compare_subsets_with_full_training()
    quick_check_molecule_distribution()
