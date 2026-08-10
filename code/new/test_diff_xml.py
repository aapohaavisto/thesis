import os
import hashlib
import subprocess
from partition import partition
from make_ensemble import train_model  # Your train_model function

def test_xml_files_are_different():
    """Test if training on different subsets produces different XML files"""
    
    # Clean up old XML files first
    print("Cleaning up old XML files...")
    for f in os.listdir("."):
        if f.startswith("GAP_mace_") and f.endswith(".xml"):
            os.remove(f)
            print(f"  Removed {f}")
    
    # Create subsets using partition
    print("\nCreating subsets with partition...")
    partition(10, 0.4, "train.xyz")  # 40% of data
    
    # Train 3 models on different subsets
    print("\nTraining models on different subsets...")
    xml_hashes = {}
    
    for i in range(3):
        gap_name = f"GAP_mace_{i}.xml"
        subset_file = f"./subsets/train_subset_{i}.xyz"
        
        print(f"\nTraining model {i} on {subset_file}...")
        train_model(gap_name, subset_file, "energy_exp")
        
        # Check if file was created
        if os.path.exists(gap_name):
            # Get file size
            size = os.path.getsize(gap_name)
            
            # Get MD5 hash of the XML file
            with open(gap_name, 'rb') as f:
                file_hash = hashlib.md5(f.read()).hexdigest()
            
            xml_hashes[i] = {'hash': file_hash, 'size': size}
            print(f"  ✓ Created {gap_name} (size: {size} bytes, hash: {file_hash[:16]}...)")
        else:
            print(f"  ✗ FAILED: {gap_name} was not created!")
            xml_hashes[i] = None
    
    # Compare the XML files
    print("\n" + "="*60)
    print("COMPARISON RESULTS:")
    print("="*60)
    
    if xml_hashes[0] and xml_hashes[1] and xml_hashes[2]:
        if xml_hashes[0]['hash'] == xml_hashes[1]['hash'] == xml_hashes[2]['hash']:
            print("\n❌ ALL XML FILES ARE IDENTICAL!")
            print("   Models are not being retrained - they're loading cached versions.")
            print("   The train_model function might not be overwriting existing files.")
        else:
            print("\n✅ XML FILES ARE DIFFERENT!")
            print(f"   Model 0 hash: {xml_hashes[0]['hash'][:16]}...")
            print(f"   Model 1 hash: {xml_hashes[1]['hash'][:16]}...")
            print(f"   Model 2 hash: {xml_hashes[2]['hash'][:16]}...")
            print("\n   Models are being trained correctly on different subsets.")
    
    return xml_hashes

# Run the test
test_xml_files_are_different()
