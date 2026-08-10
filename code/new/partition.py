from ase.io import read,write
import random
import math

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

def partition(n, percentage, train_file, folder):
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
        #print("loop")
        length = math.ceil(percentage*n_total)
        lista.extend([i]* length)
    #print(lista)
    random.shuffle(lista)
    #print(lista)
    index_to_app=0
    for i in range(0,len(lista)):
        #print(lista[i])
        #print("loop2")
        if (lista[i] not in model_list[index_to_app] and len(model_list[index_to_app])+1>=percentage*n):
            model_list[index_to_app].append(lista[i])
            index_to_app +=1
            if (index_to_app == len(model_list)):
                index_to_app = 0
        else:
            # REPLACEMENT for the while loop
            # Find the next eligible index starting from index_to_app
        
            # First, try to find indices that meet BOTH conditions
            eligible_indices = []
            for idx in range(len(model_list)):
                if (lista[i] not in model_list[idx] and 
                    len(model_list[idx]) + 1 <= math.ceil(percentage * n)):
                    eligible_indices.append(idx)
        
            if eligible_indices:
                # Find the next eligible index from current position
                found_index = None
                # Search from index_to_app to end
                for idx in range(index_to_app, len(model_list)):
                    if idx in eligible_indices:
                        found_index = idx
                        break
                # If not found, search from beginning to index_to_app-1
                if found_index is None:
                    for idx in range(0, index_to_app):
                        if idx in eligible_indices:
                            found_index = idx
                            break
            
                model_list[found_index].append(lista[i])
                index_to_app = (found_index + 1) % len(model_list)
        
            else:
                # FALLBACK: No eligible indices with length requirement
                # Find indices that only satisfy the "no duplicate" condition
                fallback_indices = []
                for idx in range(len(model_list)):
                    if lista[i] not in model_list[idx]:
                        fallback_indices.append(idx)
            
                if fallback_indices:
                    # Find the next fallback index from current position
                    found_index = None
                    for idx in range(index_to_app, len(model_list)):
                        if idx in fallback_indices:
                            found_index = idx
                            break
                    if found_index is None:
                        for idx in range(0, index_to_app):
                            if idx in fallback_indices:
                                found_index = idx
                                break
                
                    model_list[found_index].append(lista[i])
                    index_to_app = (found_index + 1) % len(model_list)
                else:
                    # ULTIMATE FALLBACK: Value exists everywhere
                    # Add to current index anyway
                    model_list[index_to_app].append(lista[i])
                    index_to_app = (index_to_app + 1) % len(model_list)
        #print(model_list)
    print(model_list)
    for i in range(0, len(model_list)):
        for a in range(0,len(model_list[i])):
            final[model_list[i][a]].append(configs[i])
    for i in range(0,n):
        #print("creating subset" + str(n))
        output_xyz = "./"+folder+f"/train_subset_{i}.xyz"

        #all_atoms=[8,1,17,7,53,16,15,9,35]

        #subset = ensure_all_atom_types(train_file,final[i], all_atoms)

        print(f"Selected {len(final[i])} / {n_total} configurations")

        # --- WRITE NEW EXTXYZ ---
        write(output_xyz, final[i])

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
        output_xyz = f"./subsets/train_subset{i}.xyz"
        subset = ensure_all_atom_types(train_file, subsets[i], all_atoms)
        print(f"Subset {i}: Selected {len(subset)} / {n_total} configurations")
        write(output_xyz, subset)






#fpartition(10,0.3, "train_ext.xyz")