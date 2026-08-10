from make_ensemble import train_ensemble_from_object_compare

gap_params = SoapTurboParams(
    sparse_files=["GAP_new.xml.sparseX.GAP_2026_4_3_180_21_23_58_2801.fixed"],
    default_sigma=[0.008, 0.04, 0, 0],
    species_n=10,
    l_max=4,
    alpha_max=[7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
    atom_sigma_r=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    atom_sigma_t=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    rcut_hard=5.0,
    rcut_soft=4.0,
    central_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    zeta=2,
    delta=0.2,
    species_Z=[6, 8, 1, 17, 7, 53, 16, 15, 9, 35],
    add_species=[1],  # F = empty list
    basis="poly3"
)

old_gap_params = SoapTurboParams(
    sparse_files=["GAP_new.xml.sparseX.GAP_2026_4_3_180_21_23_58_2801.fixed"],
    default_sigma=[0.008, 0.04, 0, 0],
    species_n=10,
    l_max=4,
    n_max=10,
    alpha_max=[7, 7, 7, 7, 7, 7, 7, 7, 7, 7],
    atom_sigma_r=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    atom_sigma_t=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
    rcut_hard=5.0,
    rcut_soft=4.0,
    central_weight=[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    zeta=1,
    delta=0.2,
    amplitude_scaling=[1.0],
    species_Z=[6, 8, 1, 17, 7, 53, 16, 15, 9, 35],
    add_species=[],
    basis="poly3",
    radial_enhancement=1,
    atom_sigma_r_scaling=[1.0],
    atom_sigma_t_scaling=[1.0],
    bonding_hard=[2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5],  # Actual values
    bonding_soft=[1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]   # Actual values
)

train_ensemble_from_object_compare(10, 0.9, "bondfolder/", "energy_exp", "dataset_bin2.xyz", "gap_con", "quip_con", gap_params, old_gap_params)