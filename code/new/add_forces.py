#!/usr/bin/env python3
"""
Script to add forces:R:3 property to extxyz file correctly.
Should look like: Properties=species:S:1:pos:R:3:forces:R:3
"""

import sys
import re

def add_zero_forces(input_file, output_file):
    """
    Add forces property to each frame in an extxyz file.
    Inserts :forces:R:3 right after pos:R:3 in the Properties section.
    """
    with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
        lines = fin.readlines()
        i = 0
        
        while i < len(lines):
            # Line 1: number of atoms
            num_atoms = int(lines[i].strip())
            fout.write(f"{num_atoms}\n")
            i += 1
            
            # Line 2: properties line
            prop_line = lines[i].rstrip('\n')
            
            # Remove surrounding quotes if present
            if prop_line.startswith('"') and prop_line.endswith('"'):
                prop_line = prop_line[1:-1]
            
            # Check if forces already exists in Properties
            if 'forces:R:3' not in prop_line:
                # Find the Properties section and add :forces:R:3 right after pos:R:3
                # Pattern: Properties=species:S:1:pos:R:3
                # Replace with: Properties=species:S:1:pos:R:3:forces:R:3
                prop_line = re.sub(
                    r'(Properties=species:S:1:pos:R:3)',
                    r'\1:forces:R:3',
                    prop_line
                )
            
            # Add quotes back
            fout.write(f'{prop_line}\n')
            i += 1
            
            # Lines 3+: atom coordinates with zero forces
            for _ in range(num_atoms):
                parts = lines[i].split()
                if len(parts) >= 4:
                    fout.write(f"{parts[0]}       {parts[1]}      {parts[2]}        {parts[3]}        0        0        0\n")
                i += 1

def add_zero_forces_simple(input_file, output_file):
    """Simpler version using string replacement."""
    with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
        lines = fin.readlines()
        i = 0
        
        while i < len(lines):
            # Number of atoms
            num_atoms = int(lines[i].strip())
            fout.write(f"{num_atoms}\n")
            i += 1
            
            # Properties line
            line = lines[i].rstrip('\n')
            
            # Remove quotes
            if line.startswith('"') and line.endswith('"'):
                line = line[1:-1]
            
            # Add forces property right after pos:R:3
            if 'forces:R:3' not in line:
                # Replace only the Properties part
                line = line.replace('Properties=species:S:1:pos:R:3', 
                                   'Properties=species:S:1:pos:R:3:forces:R:3')
            
            fout.write(f'"{line}"\n')
            i += 1
            
            # Atoms
            for _ in range(num_atoms):
                parts = lines[i].split()
                fout.write(f"{parts[0]} {parts[1]} {parts[2]} {parts[3]} 0 0 0\n")
                i += 1

def main():
    input_file = "train_duplicated.xyz"
    output_file = "train_duplicated_with_forces.xyz"
    
    try:
        add_zero_forces(input_file, output_file)
        print(f"Done! Saved to {output_file}")
        
        # Verify output
        with open(output_file, 'r') as f:
            lines = f.readlines()
            print("\nFirst frame:")
            print(f"Line 1: {lines[0].strip()}")
            print(f"Line 2: {lines[1].strip()}")
            for idx in range(2, min(7, len(lines))):
                print(f"Line {idx+1}: {lines[idx].strip()}")
                
    except FileNotFoundError:
        print(f"Error: {input_file} not found!")
        sys.exit(1)

if __name__ == "__main__":
    main()