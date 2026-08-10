import os
import hashlib
import shutil
from ase.io import read
from partition import partition

def get_subset_hash(percentage):
    """Run partition and return hash of all subset files"""
    
    # Run partition with given percentage
    partition(10, percentage/100, "train.xyz")
    
    # Calculate hash of all created subset files
    hashes = []
    for i in range(10):
        subset_file = f"./subsets/train_subset_{i}.xyz"
        if os.path.exists(subset_file):
            with open(subset_file, 'rb') as f:
                hashes.append(hashlib.md5(f.read()).hexdigest())
    
    # Combine all hashes
    combined = ''.join(sorted(hashes))
    return hashlib.md5(combined.encode()).hexdigest()

def test_partition_variations():
    """Test partition function with different percentages"""
    
    percentages = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    results = {}
    
    print("Testing partition with different percentages...")
    print("=" * 60)
    
    for pct in percentages:
        print(f"\nRunning partition with {pct}%...")
        
        # Backup existing subsets if needed
        if os.path.exists("./subsets"):
            shutil.rmtree("./subsets")
        os.makedirs("./subsets", exist_ok=True)
        
        # Get hash for this percentage
        hash_value = get_subset_hash(pct)
        results[pct] = hash_value
        
        # Also check file sizes
        total_size = 0
        for i in range(10):
            subset_file = f"./subsets/train_subset_{i}.xyz"
            if os.path.exists(subset_file):
                size = os.path.getsize(subset_file)
                total_size += size
                print(f"  Subset {i}: {size} bytes")
        
        print(f"  Total size: {total_size} bytes")
        print(f"  Hash: {hash_value[:16]}...")
    
    # Check for duplicates
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY:")
    print("=" * 60)
    
    unique_hashes = set(results.values())
    if len(unique_hashes) == 1:
        print("\n⚠️  WARNING: ALL PERCENTAGES PRODUCE IDENTICAL FILES!")
        print("   Your partition function is not using the percentage parameter correctly.")
    else:
        print(f"\n✅ SUCCESS: Found {len(unique_hashes)} different outputs")
        for pct, hash_val in results.items():
            print(f"  {pct}%: {hash_val[:16]}...")
    
    return results

# Run the test
test_partition_variations()