import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from mace.calculators import mace_off
from ase import build
from ase import Atoms
from ase.optimize import LBFGS

# Load CSV
df = pd.read_csv("../data/schrodinger_raw.csv")
filename = f"../data/schrodinger.xyz"
with open(filename, "w") as f:
    for row in df.iterrows():
    
        smiles = row[1]["Compound_Structure"]
        energy = row[1]["FEP_Hydration_dG"]

        # Create molecule
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)

        # Generate 3D conformer
        AllChem.EmbedMolecule(mol)  

        conf = mol.GetConformer()
        atoms = mol.GetAtoms()

        symbols = []
        positions = []

        for atom in atoms:
            pos = conf.GetAtomPosition(atom.GetIdx())
            symbols.append(atom.GetSymbol())
            positions.append([pos.x, pos.y, pos.z])

        # Convert to ASE atoms
        atoms = Atoms(symbols=symbols, positions=positions)

        # Attach MACE-OFF calculator
        atoms.calc = mace_off(model="medium", device="cpu")

        # Geometry optimization
        opt = LBFGS(atoms)
        opt.run(fmax=0.02)

        # Write XYZ
        f.write(f"{len(atoms)}\n")
        f.write(
            f'Properties=species:S:1:pos:R:3 FEP_Hydration_dG={energy} SMILES="{smiles}"\n'
        )

        for atom, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
            f.write(f"{atom} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}\n")

        print(smiles)