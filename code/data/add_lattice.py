input_file = "schrodinger.xyz"
output_file = "schrodinger_lattice.xyz"

lattice_line = 'Lattice="20.0 0.0 0.0 0.0 20.0 0.0 0.0 0.0 20.0" '

with open(input_file, "r") as f:
    lines = f.readlines()

new_lines = []

for line in lines:
    # If line has Properties but no Lattice, prepend lattice
    if "Properties=" in line and "Lattice=" not in line:
        line = lattice_line + line
    new_lines.append(line)

with open(output_file, "w") as f:
    f.writelines(new_lines)

print("Done. Output written to", output_file)