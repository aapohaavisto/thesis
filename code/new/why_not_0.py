import numpy as np
import os
from ase.io import read
import subprocess
from make_ensemble import train_ensemble

def test_100_percent_bootstrap():
    """Test why 100% training doesn't produce zero STD"""
    
    print("="*60)
    print("TESTING 100% BOOTSTRAP CASE")
    print("="*60)
    
    # Clean previous models - use correct pattern
    print("\n1. Cleaning old XML files...")
    for f in os.listdir("."):
        # Fix: Look for GAP_mace followed by number (no underscore)
        if f.startswith("GAP_mace") and f.endswith(".xml"):
            os.remove(f)
            print(f"   Removed {f}")
    
    # Train ensemble with 100% data
    print("\n2. Training ensemble with 100% data...")
    train_ensemble(10, 1.0, "bootpercentage100", "energy_exp")
    
    # Check subset sizes
    print("\n3. Checking subset sizes...")
    subset_sizes = []
    for i in range(10):
        subset_file = f"./subsets/train_subset_{i}.xyz"
        if os.path.exists(subset_file):
            frames = read(subset_file, index=":")
            size = len(frames)
            subset_sizes.append(size)
            print(f"   Subset {i}: {size} configurations")
        else:
            print(f"   Subset {i}: FILE NOT FOUND!")
    
    # Check if all subsets are identical
    print("\n4. Checking if subsets are identical...")
    first_subset_hash = None
    all_identical = True
    
    for i in range(10):
        subset_file = f"./subsets/train_subset_{i}.xyz"
        if os.path.exists(subset_file):
            import hashlib
            with open(subset_file, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            
            if first_subset_hash is None:
                first_subset_hash = file_hash
                print(f"   Subset 0 hash: {file_hash[:16]}...")
            else:
                if file_hash == first_subset_hash:
                    print(f"   Subset {i}: SAME as subset 0")
                else:
                    print(f"   Subset {i}: DIFFERENT from subset 0")
                    all_identical = False
    
    if all_identical:
        print("\n   ✓ All subsets are IDENTICAL (as expected for 100%)")
    else:
        print("\n   ✗ WARNING: Subsets are DIFFERENT for 100%!")
        print("     Partition function is not using percentage correctly!")
    
    # Check XML files - FIXED PATTERN
    print("\n5. Checking XML files...")
    xml_hashes = []
    for i in range(10):
        # FIX: Remove the underscore to match actual files
        xml_file = f"GAP_mace{i}.xml"  # Changed from GAP_mace_{i}.xml
        if os.path.exists(xml_file):
            with open(xml_file, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            size = os.path.getsize(xml_file)
            xml_hashes.append(file_hash)
            print(f"   Model {i}: {size} bytes, hash={file_hash[:16]}...")
        else:
            print(f"   Model {i}: FILE NOT FOUND! (looking for {xml_file})")
    
    # Check if all XML files are identical
    if len(set(xml_hashes)) == 1 and len(xml_hashes) > 0:
        print("\n   ✓ All XML files are IDENTICAL (good for 100%)")
    elif len(xml_hashes) > 0:
        print("\n   ✗ XML files are DIFFERENT!")
        print("     Models are not identical despite training on same data!")
    else:
        print("\n   ✗ No XML files found!")
    
    # Check predictions
    print("\n6. Checking predictions on test set...")
    all_predictions = []
    
    for i in range(10):
        output_file = f"./bootpercentage100/quip_partition_{i}.xyz"
        if os.path.exists(output_file):
            atoms_list = read(output_file, index=":")
            energies = [atoms.get_potential_energy() for atoms in atoms_list]
            all_predictions.append(energies)
            print(f"   Model {i}: first 3 predictions = {energies[:3]}")
        else:
            print(f"   Model {i}: Prediction file not found!")
    
    if all_predictions:
        all_predictions = np.array(all_predictions)
        std_across_models = np.std(all_predictions, axis=0)
        mean_std = np.mean(std_across_models)
        print(f"\n   Mean standard deviation across models: {mean_std:.6f}")
        
        if mean_std < 1e-6:
            print("   ✓ STD is effectively zero (good!)")
        else:
            print(f"   ✗ STD is {mean_std:.6f} (not zero!)")
            print("     Predictions vary across models despite 100% training data!")
    
    return all_predictions

# Run the test
test_100_percent_bootstrap()