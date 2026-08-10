"""
Read an XYZ file, calculate total energy using ASE,
and add the value as a new field called "energy2".
"""

import sys
from ase.io import read, write
from ase.calculators.emt import EMT  # Example calculator - replace with your actual calculator

def add_energy_field(input_xyz, output_xyz, calculator=None):
    """
    Read XYZ file, attach calculator, compute energy, and write with energy2 field.
    
    Parameters:
    - input_xyz: Path to input XYZ file
    - output_xyz: Path to output XYZ file
    - calculator: ASE calculator (e.g., EMT, MACE, GPAW). If None, uses EMT as placeholder.
    """
    
    # Read all frames from XYZ file
    atoms_list = read(input_xyz, index=':')
    
    print(f"Processing {len(atoms_list)} frames from {input_xyz}")
        
    # Process each frame
    for i, atoms in enumerate(atoms_list):
        # Attach calculator
        
        # Compute total energy
        energy = atoms.get_total_energy()
        
        # Add to info dictionary or as an array
        # Option 1: Add to atoms.info (will be written to XYZ comment line)
        atoms.info['energy2'] = energy
        
        # Option 2: Also add as an array property (for extended XYZ format)
        
        print(f"Frame {i+1}: Energy = {energy:.6f} eV")
    
    # Write to new XYZ file (with energy2 in comment line)
    write(output_xyz, atoms_list)
    print(f"\nWritten {len(atoms_list)} frames to {output_xyz}")
    print("Energy values are stored in the comment line (energy2 field).")

def main():
    """Command line interface."""
    if len(sys.argv) < 3:
        print("Usage: python add_energy_field.py <input.xyz> <output.xyz>")
        print("Example: python add_energy_field.py train.xyz train_with_energy.xyz")
        sys.exit(1)
    
    input_file = sys.argv[1]
    output_file = sys.argv[2]
    
    add_energy_field(input_file, output_file)

if __name__ == "__main__":
    main()