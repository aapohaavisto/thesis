# remove_virial.py
input_file = "database_mace_off.xyz"
output_file = "database_no_virial.xyz"

with open(input_file, "r") as f_in, open(output_file, "w") as f_out:
    for line in f_in:
        if line.startswith("Properties=") or line.startswith("Lattice=") or line.startswith("#"):
            # Remove 'virial' from the line
            new_line = line.replace("virial:R:6", "")  # or replace ":v" if that's what appears
            new_line = new_line.replace("  ", " ")    # optional: remove double spaces
            f_out.write(new_line)
        else:
            # Copy the rest of the file unchanged
            f_out.write(line)