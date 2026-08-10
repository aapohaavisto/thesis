from ase.io import read,write
import random

def ensure_all_atom_types(configs, subset, all_atom_types):
    """
    Ensure subset contains configurations with all required atom types.
    """
    # Get atom types present in subset
    subset_types = set()
    configs = read(configs, index=":")
    for config in subset:
        atom_types = tuple(sorted(set(config.get_atomic_numbers())))
        subset_types.update(atom_types)
    
    # Find missing atom types
    missing_types = set(all_atom_types) - subset_types
    
    # Add configurations containing missing types
    for missing in missing_types:
        for config in configs:
            if missing in config.get_atomic_numbers():
                subset.append(config)
                break
    
    return subset

def partition(n, percentage, train_file):
    print("partitioning")
    lista = []
    configs = read(train_file, index=":")  # read all frames
    n_total = len(configs)
    # CORRECTED: Create 2D model_list with n empty lists
    model_list = [[] for _ in range(n_total)]  # Each inner list is independent
    
    # CORRECTED: Create final as list of n empty lists
    final = [[] for _ in range(n)]
    round=0

    for i in range(0,n):
        length = int(percentage*n_total)
        lista.extend([i]* length)
    print(lista)
    random.shuffle(lista)
    index_to_app=0
    for i in range(0,len(lista)):
        if (lista[i] not in model_list[index_to_app] and len(model_list[index_to_app]) == round):
            model_list[index_to_app].append(lista[i])
            index_to_app +=1
            if (index_to_app == len(model_list)):
                index_to_app = 0
        else:
            subindex = index_to_app
            while (lista[i] in model_list[subindex] and len(model_list[subindex]) == round):
                subindex += 1
                if (subindex == len(model_list)):
                    subindex = 0
            model_list[subindex].append(lista[i])
    round += 1
    for i in range(0, len(model_list)):
        for a in range(0,len(model_list[i])):
            final[model_list[i][a]].append(configs[i])
    for i in range(0,n):
        output_xyz = f"./subsets/train_subset_{i}.xyz"

        all_atoms=[8,1,17,7,53,16,15,9,35]

        subset = ensure_all_atom_types(train_file,final[i], all_atoms)

        print(f"Selected {len(subset)} / {n_total} configurations")

        # --- WRITE NEW EXTXYZ ---
        write(output_xyz, subset)

def partition_deep(n, train_file):
    configs = read(train_file, index=":")  # read all frames
    n_total = len(configs)
    
    # Create n empty subsets (not n_total!)
    subsets = [[] for _ in range(n)]
    
    # Calculate target size for each subset
    target_size = int(percentage * n_total)
    
    # Create list of all config indices and shuffle
    config_indices = list(range(n_total))
    random.shuffle(config_indices)
    
    # Create list of subset assignments (0 to n-1) for each config
    assignments = []
    for i in range(n):
        assignments.extend([i] * target_size)
    random.shuffle(assignments)
    
    # Assign configs to subsets
    for idx in range(min(len(assignments), len(config_indices))):
        subset_idx = assignments[idx]
        config_idx = config_indices[idx]
        subsets[subset_idx].append(configs[config_idx])
    
    # Write output files
    all_atoms = [8, 1, 17, 7, 53, 16, 15, 9, 35]
    
    for i in range(n):
        output_xyz = f"./subsets/train_subset_{i}.xyz"
        subset = ensure_all_atom_types(train_file, subsets[i], all_atoms)
        print(f"Subset {i}: Selected {len(subset)} / {n_total} configurations")
        write(output_xyz, subset)






partition(10,1.0, "train.xyz")