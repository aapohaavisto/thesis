#from mace.cli.eval_configs import main as mace_eval_configs_main
import sys
#from aseMolec import pltProps as pp
from ase.io import read, write
import matplotlib.pyplot as plt
#from aseMolec import extAtoms as ea
import numpy as np
import random
import yaml
from pathlib import Path
#from train_mace import train_mace
import os
from scipy.stats import pearsonr, spearmanr


def eval_mace(configs, model, output):
    sys.argv = ["program", "--configs", configs, "--model", model, "--output", output]
    mace_eval_configs_main()

def plot_RMSEs(db, labs):
    ea.rename_prop_tag(db, 'MACE_energy', 'energy_mace') #Backward compatibility
    ea.rename_prop_tag(db, 'MACE_forces', 'forces_mace') #Backward compatibility

    plt.figure(figsize=(9,6), dpi=100)
    plt.subplot(1,3,1)
    pp.plot_prop(ea.get_prop(db, 'bind', '_xtb', True).flatten(), \
                 ea.get_prop(db, 'bind', '_mace', True).flatten(), \
                 title=r'Energy $(\rm eV/atom)$ ', labs=labs, rel=False)
    plt.subplot(1,3,2)
    pp.plot_prop(ea.get_prop(db, 'info', 'energy_xtb', True).flatten(), \
                 ea.get_prop(db, 'info', 'energy_mace', True).flatten(), \
                 title=r'Energy $(\rm eV/atom)$ ', labs=labs, rel=False)
    plt.subplot(1,3,3)
    pp.plot_prop(np.concatenate(ea.get_prop(db, 'arrays', 'forces_xtb')).flatten(), \
                 np.concatenate(ea.get_prop(db, 'arrays', 'forces_mace')).flatten(), \
                 title=r'Forces $\rm (eV/\AA)$ ', labs=labs, rel=False)
    plt.tight_layout()
    return

def analyze(test_file,savefig, ref_energy_key):
#folder = "quip_tests_real"
# test_file = "test.xyz"
   #ref_energy_key = "energy_exp"     # change if needed
    #gap_energy_key = "energy"         # GAP energy key
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info["FEP_Hydration_dG"] for a in ref_atoms])
    gap_energies=[]
    gap_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])

    mae = 0
    errors = []

    

    for i in range(0, len(ref_energies)): 
        mae += np.abs(ref_energies[i]-gap_energies[i]) 
    mae = float(mae)/len(ref_energies)

    plt.figure(figsize=(6, 6))
    plt.scatter(ref_energies, gap_energies, color='blue',label=f'Data (MAE={mae:.4f})')
    plt.plot([ref_energies.min(), ref_energies.max()],
            [ref_energies.min(), ref_energies.max()],
            "k--", lw=1)
    plt.xlabel("Reference energy")
    plt.ylabel("MACE energy")
    #plt.title("(MAE=" + str(mae))
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(savefig)
    #plt.show()
    return mae

def analyze_committee(folder, test_file, ref_energy_key, n_discard, name):
    print("analyzing committee")
#folder = "quip_tests_real"
# test_file = "test.xyz"
   #ref_energy_key = "energy_exp"     # change if needed
    gap_energy_key = "energy"         # GAP energy key
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
    gap_energies=[]
    n_inside=0
    gap_energies_new=[]
    points = 0
    for filename in os.listdir(folder):
        points+=1
        print(filename + " read")
        #if not filename.endswith("quip.xyz"):
        #    continue
        file_path = os.path.join(folder, filename)
        gap_atoms = read(file_path, ":")
        #gap_energies.append(np.array([a.info["MACE_energy"] for a in gap_atoms]))
        gap_energies.append(np.array([a.get_total_energy() for a in gap_atoms]))
    means = []
    vars_ = []
    

    for i in range(0,n_discard+1):
        temp = []
        print("points-i: " + str(points-i))
        print("gap_energies" +str(len(gap_energies)))
        y = points -i
        if (i>0):
            y += 1
        for a in range(0,len(ref_energies)):
            supertemp = []
            for c in range(0,y):
                supertemp.append(gap_energies[c][a])
            temp.append(supertemp)
        for a in range(0,len(temp)):
            avg = sum(temp[a]) / len(temp[a])
        
            # find the value farthest from the average
            idx = np.argmax(np.abs(temp[a] - avg))

        

            # remove that element
            if (i != 0):
                temp[a] = np.delete(temp[a], idx)
        if (i == n_discard):
            temp = np.array(temp)
            for a in range(0,len(temp)):
                if (temp[a].min() <= ref_energies[a] <= temp[a].max()):
                    n_inside += 1
        xz = points
        if (i>0):
            xz = points-i

        for a in range(0,xz):
            list_x = []
            for c in range(0,len(ref_energies)):
                list_x.append(temp[c][a])
            gap_energies_new.append(list_x)
        gap_energies=gap_energies_new
        gap_energies_new=[]

    for i in range (0,len(ref_energies)):
        mean_sum = 0
        for a in range (0,len(gap_energies)):
            mean_sum += gap_energies[a][i]
        means.append(mean_sum/float(len(gap_energies)))
        variance_sum=0
        for a in range (0,len(gap_energies)):
            variance_sum += abs(gap_energies[a][i]-means[i])
        vars_.append((variance_sum/float(len(gap_energies)-1)))

    inside_percentage=n_inside/len(ref_energies)

    means = np.array(means)
    stds = np.array(vars_)   # now actual std devs

    errors = means - ref_energies
    errors = [x for x in errors if not np.isnan(x)]

    mae = np.mean(np.abs(errors))
    error_std = np.std(errors, ddof=1)
    mean_std=np.mean(vars_)

    

    min_val = min(ref_energies)
    max_val = max(ref_energies)
    stds_real = []
    for i in range(0,len(gap_energies[0])):
        temp_list = []
        for a in range(0,len(gap_energies)):
            temp_list.append(gap_energies[a][i])
        stds_real.append(np.std(temp_list))
    pearson_corr, pearson_p = pearsonr(stds_real, errors)
    spearman_corr, spearman_p = spearmanr(stds_real, errors)
    #plt.plot([min_val, max_val], [min_val, max_val])
    plt.figure()
    plt.scatter(stds_real,errors)
    textstr = f'Pearson r={pearson_corr:.2f} p={pearson_p:.3f}\nSpearman ρ={spearman_corr:.2f} p={spearman_p:.3f}'
    plt.gca().text(0.98, 0.98, textstr, transform=plt.gca().transAxes, 
               fontsize=7,
               verticalalignment='top', 
               horizontalalignment='right')
    plt.xlabel('Std of the committee predictions(kcal/mol)')
    plt.ylabel('Error of the committee prediction(kcal/mol)')
    plt.title(f"Real error vs. standard deviation, discarding {n_discard} predictions")
    #for energies in gap_energies:
    #    plt.scatter(ref_energies, energies, alpha=0.5)
   
    #plt.scatter(ref_energies, means, s=80,              # bigger size
    #        marker='o',        # keep simple
    #        edgecolors='black',# outline makes them pop
    #        linewidths=1.5,
    #        zorder=3,  
    #        label='means')
    #plt.plot(labels1, values2, '-o', label = "mSTD")
    #plt.ylabel('Predicted energy(kcal/mol)')
    #plt.xlabel('Real energy(kcal/mol)')
    #plt.title(f"MAE:{mae}")
    #plt.legend()
    plt.savefig('MACE_new_+' + name + "std_vs_err")
    #plt.show()
    print("stds:"+str(stds_real))
    print("errors:"+str(errors))
    return (mae,vars_, inside_percentage) #fix vars, do not use


def train_committee(n, percentage, train, test, folder):

    folder = "committee"

    if not os.path.exists(folder):
        os.makedirs(folder)
    for i in range(0,n):
        input_xyz = train
        output_xyz = f"./subsets/train_subset_{i}.xyz"
        config_file = "config.yml"
        fraction = percentage  # e.g. 20% of configurations

        # --- LOAD CONFIGURATIONS ---
        random.seed()
        configs = read(input_xyz, index=":")  # read all frames

        # --- SAMPLE SUBSET ---
        n_total = len(configs)
        n_select = max(1, int(fraction * n_total))
        subset = random.sample(configs, n_select)

        print(f"Selected {n_select} / {n_total} configurations")

        # --- WRITE NEW EXTXYZ ---
        write(output_xyz, subset)

        # --- UPDATE YAML CONFIG ---
        with open(config_file, "r") as f:
            config = yaml.safe_load(f)

        config["train_file"] = output_xyz

        with open(config_file, "w") as f:
            yaml.dump(config, f, sort_keys=False)

        print(f"Updated {config_file} with train_file = '{output_xyz}'")  

        print("Training MACE")

        train_mace("config.yml")

        eval_mace(configs=test,
          model="MACE_models/mace01_run-123_stagetwo.model",
          output="./" + folder + "/MACE_committee" + i + ".xyz")
        print("Analyzing file")
    mae, vars =analyze_committee(folder,test, "MACE_energy")
    print("MAE: " + mae)

    return mae, vars

def compare_discard(folder, test_file, energy_key):
    maes = []
    insides = []
    for i in range(0,10):
        mae, vars, inside =analyze_committee(folder, test_file, energy_key, i, f"discard_forces{i}")
        maes.append(mae)
        insides.append(inside)
    
    x = list(range(0, 10))

    fig, ax1 = plt.subplots()

    # MAE (left axis)
    line1, = ax1.plot(x, maes, marker='o', label="MAE")
    ax1.set_xlabel("Discard iterations")
    ax1.set_ylabel("MAE")

    # Inside percentage (right axis)
    ax2 = ax1.twinx()
    line2, = ax2.plot(x, insides, marker='s', linestyle='--', label="Inside (%)")
    ax2.set_ylabel("Inside (%)")

    # --- Combined legend ---
    lines = [line1, line2]
    labels = [line.get_label() for line in lines]
    ax1.legend(lines, labels, loc="best")

    plt.title("MAE and Inside Percentage vs Discard Iterations")
    plt.savefig("Discard_test_forces")
    plt.show()  
    
#for i in range(0,10):
#    analyze_committee("committee", "test.xyz", "energy_exp", i)
compare_discard("GAP40abs", "test_old.xyz", "energy_exp")
#mae, vars, in_perc =analyze_committee("committee", "test.xyz", "energy_exp", 4)
#print#(mae)
#train_committee(10, 0.4, "train.xyz", "test.xyz")
#eval_mace(configs="test.xyz",
          #model="MACE_models/mace01_run-123_stagetwo.model",
          #output="solvent_test.xyz")
#eval_mace(configs="train.xyz",
          #model="MACE_models/mace01_run-123_stagetwo.model",
          #output="solvent_train.xyz")
#analyze("solvent_test.xyz", "MACE_first", "MACE_energy")
#analyze("solvent_train.xyz", "MACE_train", "MACE_energy")
#analyze("schrodinger_fitted.xyz","schrodinger.png","MACE_energy")
#eval_mace("../data/schrodinger.xyz", "MACE_models/mace01_run-123_stagetwo.model","schrodinger_fitted.xyz")

#test_data = train_data[:3]+read('solvent_test.xyz', ':') #append the E0s for computing atomization energy errors
#plot_RMSEs(test_data, labs=['XTB', 'MACE'])
