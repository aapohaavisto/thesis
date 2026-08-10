import pandas as pd
from ase.io import iread, write
from ase import Atoms
from mace.calculators import mace_off
from ase import build
from ase import Atoms

from ase.optimize import LBFGS

# Load CSV


calc = mace_off(model="medium", device="cpu")
filename = f"../data/database_mace_off.xyz"
with open(filename, "w") as f:
    for structure in iread("../data/database.xyz", ":"):  
        # Attach MACE-OFF calculator
        structure.calc=calc
        # Geometry optimization
        opt = LBFGS(structure)
        opt.run(fmax=0.02)

        # Write XYZ
        write(f, structure, format="extxyz")

       