# remove_virial.py

import re

input_file = "database_mace_off.xyz"
output_file = "database_no_virial.xyz"

stress_pattern = re.compile(r'stress="[^"]*"')

with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
    for line in f_in:
        if line.startswith("Properties=") or line.startswith("Lattice=") or line.startswith("#"):
            # Remove 'virial' from the line
            line = stress_pattern.sub("", line)
            # optionally remove double spaces
            line = re.sub(r'\s{2,}', " ", line)
            f_out.write(line)
        else:
            # Copy the rest of the file unchanged
            
            f_out.write(line)