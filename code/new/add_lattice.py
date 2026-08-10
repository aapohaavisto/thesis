import re

def add_lattice_to_extxyz(input_file, output_file, lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0"):
    """
    Add Lattice parameter to every extxyz description line.
    """
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    with open(output_file, 'w') as f:
        i = 0
        while i < len(lines):
            # Write number of atoms line
            f.write(lines[i])
            i += 1
            
            # Modify the comment/description line
            if i < len(lines):
                comment_line = lines[i].strip()
                
                # Check if Lattice already exists
                if 'Lattice=' not in comment_line:
                    # Add Lattice at the beginning
                    if comment_line.startswith('Properties='):
                        new_comment = f'Lattice="{lattice}" {comment_line}'
                    else:
                        new_comment = f'Lattice="{lattice}" {comment_line}'
                    f.write(new_comment + '\n')
                else:
                    # Replace existing Lattice
                    new_comment = re.sub(r'Lattice="[^"]*"', f'Lattice="{lattice}"', comment_line)
                    f.write(new_comment + '\n')
                i += 1
            
            # Write atom lines
            if i < len(lines):
                try:
                    natoms = int(lines[i-2].strip())
                    for _ in range(natoms):
                        if i < len(lines):
                            f.write(lines[i])
                            i += 1
                except ValueError:
                    # If not a number, just continue
                    pass
    
    print(f"Added lattice to {output_file}")

# Usage
add_lattice_to_extxyz("train_ext.xyz", "train_ext_fixed.xyz")
add_lattice_to_extxyz("test_ext.xyz", "test_ext_fixed.xyz")
