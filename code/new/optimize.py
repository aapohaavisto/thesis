from cross_validate import cross_validate
from make_ensemble import create_soap_turbo_params
import optuna
from typing import List

def objective_gap(trial):
    try:
        species_Z = [1, 6, 7, 8, 13, 14, 15, 16, 17, 11, 19]
        species_n = len(species_Z)

        d_sigma = trial.suggest_float("default_sigma", 0, 4)
        rcut_soft = trial.suggest_float("rcut_soft", 0.5, 7)
        transition_width = trial.suggest_float("transition_width", 0, 4)

        params_dict = {
        "species_Z": species_Z,
        "species_n": species_n,
        "add_species": [2],
        "sparse_files": ["GAP_schrodinger.xml.sparseX.GAP_2026_3_24_120_11_0_23_2941.fixed"],
        "default_sigma": [d_sigma, 0, 0, 0],
        "l_max": trial.suggest_int("l_max", 4, 8),
        "n_max": trial.suggest_int("n_max", 4, 8),
        "alpha_max": [trial.suggest_int(f"alpha_max_{i}", 3, 8) for i in range(species_n)],
        "atom_sigma_r": [trial.suggest_float(f"sr_{i}", 0, 4) for i in range(species_n)],
        "atom_sigma_t": [trial.suggest_float(f"st_{i}", 0, 4) for i in range(species_n)],
        "rcut_soft": rcut_soft,
        "rcut_hard": rcut_soft + transition_width,
        "central_weight": [trial.suggest_float(f"cw_{i}", 0, 3) for i in range(species_n)],
        "zeta": trial.suggest_int("zeta", 1, 4),
        "amplitude_scaling": [trial.suggest_float(f"as_{i}", 0, 3) for i in range(species_n)],
        "delta": trial.suggest_float("delta", 1e-3, 0.5, log=True),
        "basis": trial.suggest_categorical("basis", ["poly3", "poly3gauss"]),
        "radial_enhancement": trial.suggest_categorical("radial_enhancement", [0, 1, 2]),
        "atom_sigma_r_scaling": [trial.suggest_float(f"rs_{i}", 0, 3) for i in range(species_n)],
        "atom_sigma_t_scaling": [trial.suggest_float(f"ts_{i}", 0, 3) for i in range(species_n)],
        }
        soap_turbo_params = create_soap_turbo_params(**params_dict)
        return cross_validate("../data/schrodinger_lattice.xyz", 10, "FEP_Hydration_dG", "../data/schrodinger_cross_validate", False, soap_turbo_params)

    except Exception as e:
        print(f"Trial failed, pruning: {e}")
        raise optuna.TrialPruned()





study = optuna.create_study()  # Create a new study.
study.optimize(objective_gap, n_trials=1000)
print(f"Best params is {study.best_params} with value {study.best_value}")