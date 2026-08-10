from evaluate import eval_mace, analyze_committee
import os
import random
from ase.io import read, write
import yaml
import shutil
from train_mace import train_mace
import matplotlib.pyplot as plt
import numpy as np
from partition import partition

def train_committee_helper(n, percentage, train, test, savefolder):

    #eliminate from test the species that include atoms that train do not have, update config.yml

    folder = savefolder
    maes = []
    partition(n, percentage, "train.xyz")
    if not os.path.exists(folder):
        os.makedirs(folder)
    if not os.path.exists("subsets"):
        os.makedirs("subsets")
    for i in range(0,n):
        configname=f"mace_run_{i}"
        output_folder=f"mace_models_{i}"
        if os.path.exists(output_folder):
            for filename in os.listdir(output_folder):
                file_path = os.path.join(output_folder, filename)
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)      # delete file
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)  # delete subfolder
        input_xyz = train
        output_xyz = f"./subsets/train_subset_{i}.xyz"
        config_file = "config.yml"
        

        # --- UPDATE YAML CONFIG ---
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)

        config["train_file"] = output_xyz
        config["name"] = configname
        config["log_dir"] = output_folder
        config["model_dir"] = output_folder
        config["checkpoints_dir"] = output_folder
        config["results_dir"] = output_folder

        # --- rebuild species list from scratch ---
        #configs = read(output_xyz, index=":")

        #present_species = set()
        #for c in configs:
         #   present_species.update(c.get_atomic_numbers())

        #present_species = sorted(int(z) for z in present_species)

        #print("Rebuilding E0s from subset species:", present_species)

# --- overwrite E0s completely ---
        #config["E0s"] = {z: 0 for z in present_species}

        with open(config_file, "w") as f:
            yaml.dump(config, f, sort_keys=False)

        print(f"Updated {config_file} with train_file = '{output_xyz}'")  

        print("Training MACE")
        train_mace("config.yml")
        eval_mace(configs=test,
          model=output_folder +"/" + configname + "_run-123_stagetwo.model",
          output = f"./{folder}/MACE_committee_{i}.xyz")
    print("Analyzing file")
    mae, vars, ip =analyze_committee(folder,test, "e_diff",0, percentage)
    print("MAE: " + str(mae))
    return mae    

    


## TEE MACE COMMITTEE ERI PARAMETREILLA
def train_committees():
    maes = []
    for i in range(3, 11):
        percent = i*0.1
        print("train committee with percent" + str(percent))
        maes.append(train_committee_helper(10,percent ,"train.xyz", "test.xyz", "committee_"+str(percent)))
    # Your MAE values for fractions from 0.1 to 1.0
    fractions = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    # Create the plot
    plt.figure(figsize=(10, 6))

    # Plot MAE values
    plt.plot(fractions, maes, 'o-', linewidth=2, markersize=8, 
         color='blue', label='MAE')

    # Add labels and title
    plt.xlabel('Fraction of Training Data in committee', fontsize=16)
    plt.ylabel('Mean Absolute Error (MAE)', fontsize=16)
    plt.title('MAE vs Training Set Size on energy difference', fontsize=16)

    # Add grid
    #plt.grid(True, alpha=0.3)

    # Set x-axis ticks to show all fractions
    #plt.xticks(fractions)

    # Optionally add value labels on points
    



    # Adjust layout
    plt.tight_layout()

    # Show plot
    plt.savefig("MACE_diff, committee_plot", dpi=300, bbox_inches='tight')
    plt.show()


  

#train_committee_helper(10, 0.1, "train.xyz", "test.xyz", "committee")
train_committees()
## käytä hanwenin dataa, paljon enemmän datapisteitä, parempi fitti
