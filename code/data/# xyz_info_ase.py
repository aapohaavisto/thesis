# xyz_total_atoms.py
from ase.io import read
from collections import Counter

def analyze_xyz(file_path):
    frames = read(file_path, ":")  # read all frames

    total_counts = Counter()

    for atoms in frames:
        symbols = atoms.get_chemical_symbols()
        total_counts.update(symbols)

    print("Total atoms across all frames:\n")
    for symbol, count in total_counts.items():
        print(f"{symbol}: {count}")


if __name__ == "__main__":
    analyze_xyz("database_no_virial.xyz")