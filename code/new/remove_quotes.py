#!/usr/bin/env python3
"""
Script to remove quotes around the property line in extxyz file.
"""

import sys

def remove_quotes_from_properties(input_file, output_file):
    """
    Remove quotes around the second line (properties line) of each frame.
    """
    with open(input_file, 'r') as fin, open(output_file, 'w') as fout:
        lines = fin.readlines()
        i = 0
        
        while i < len(lines):
            # Line 1: number of atoms
            num_atoms = int(lines[i].strip())
            fout.write(f"{num_atoms}\n")
            i += 1
            
            # Line 2: properties line - remove quotes
            prop_line = lines[i].rstrip('\n')
            # Remove surrounding quotes if present
            if prop_line.startswith('"') and prop_line.endswith('"'):
                prop_line = prop_line[1:-1]
            fout.write(f"{prop_line}\n")
            i += 1
            
            # Write all atom lines as-is
            for _ in range(num_atoms):
                fout.write(lines[i])
                i += 1

def main():
    input_file = "train_with_forces.xyz"  # Change to your input file
    output_file = "train_with_forces.xyz"
    
    try:
        remove_quotes_from_properties(input_file, output_file)
        print(f"Done! Saved to {output_file}")
        
        # Verify output
        with open(output_file, 'r') as f:
            lines = f.readlines()
            print("\nFirst frame after removing quotes:")
            print(f"Line 1: {lines[0].strip()}")
            print(f"Line 2: {lines[1].strip()}")
            
    except FileNotFoundError:
        print(f"Error: {input_file} not found!")
        sys.exit(1)

if __name__ == "__main__":
    main()