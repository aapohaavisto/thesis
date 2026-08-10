import re
import os

def remove_energy_fields_text(input_file, output_file=None, fields_to_remove=['energy_ext', 'energy_calc']):
    """
    Remove energy fields using direct text manipulation (no ASE).
    Faster for very large files.
    """
    if output_file is None:
        output_file = input_file + '.cleaned'
    
    with open(input_file, 'r') as f:
        lines = f.readlines()
    
    cleaned_lines = []
    i = 0
    removed_count = 0
    
    while i < len(lines):
        # Write number of atoms line
        if not lines[i].strip():
            cleaned_lines.append(lines[i])
            i += 1
            continue
            
        try:
            natoms = int(lines[i].strip())
            cleaned_lines.append(lines[i])
            i += 1
            
            # Process comment line
            if i < len(lines):
                comment = lines[i]
                
                # Remove specified fields
                for field in fields_to_remove:
                    # Pattern matches field=value (with possible spaces)
                    pattern = rf'{field}=[^\s]+'
                    if re.search(pattern, comment):
                        comment = re.sub(pattern, '', comment)
                        removed_count += 1
                
                # Clean up extra spaces
                comment = re.sub(r'\s+', ' ', comment).strip()
                
                # Ensure Properties= is still there
                if not comment.startswith('Properties='):
                    comment = f"Properties=species:S:1:pos:R:3 pbc:T:T:T"
                
                cleaned_lines.append(comment + '\n')
                i += 1
            
            # Copy atom lines
            for _ in range(natoms):
                if i < len(lines):
                    cleaned_lines.append(lines[i])
                    i += 1
                    
        except ValueError:
            cleaned_lines.append(lines[i])
            i += 1
    
    # Write output
    with open(output_file, 'w') as f:
        f.writelines(cleaned_lines)
    
    print(f"Removed {removed_count} field instances")
    print(f"Saved to {output_file}")
    return output_file

# Usage
remove_energy_fields_text("train_ext_fixed.xyz", "train_ext_fixed.xyz")
remove_energy_fields_text("test_ext_fixed.xyz", "test_ext_fixed.xyz")
