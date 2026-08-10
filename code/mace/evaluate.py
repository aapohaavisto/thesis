from mace.cli.eval_configs import main as mace_eval_configs_main
import sys
#from aseMolec import pltProps as pp
from ase.io import read, write
import matplotlib.pyplot as plt
#from aseMolec import extAtoms as ea
import numpy as np
import random
import yaml
from pathlib import Path
from train_mace import train_mace
import os
import math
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
        gap_energies.append(np.array([a.info["MACE_energy"] for a in gap_atoms]))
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
    plt.savefig('MACE_new_+' + str(name) + "std_vs_err.png")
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
        mae, vars, inside =analyze_committee(folder, test_file, energy_key, i, f"discard_MACEdiffparam{i}")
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
    plt.savefig("Discard_test_diff_MACE_diffparam.png")
    plt.show()  
    
def analyze_committee2(folder, test_file, ref_energy_key, name):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
    gap_energies = []
    
    # Read all committee member predictions
    for filename in os.listdir(folder):
        if filename.endswith(".xyz"):
            print(filename + " read")
            file_path = os.path.join(folder, filename)
            gap_atoms = read(file_path, ":")
            # Make sure we have the same number of atoms as ref_energies
            member_energies = np.array([a.info["MACE_energy"] for a in gap_atoms])
            if len(member_energies) != len(ref_energies):
                print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(ref_energies)}")
                # Trim or pad as needed - here we'll trim to the smaller size
                min_len = min(len(member_energies), len(ref_energies))
                member_energies = member_energies[:min_len]
                if len(gap_energies) == 0:  # Only trim ref_energies once
                    ref_energies = ref_energies[:min_len]
            gap_energies.append(member_energies)
    
    # Ensure all committee members have the same length
    min_configs = min(len(e) for e in gap_energies)
    if min_configs < len(ref_energies):
        print(f"Trimming reference energies to {min_configs} configurations")
        ref_energies = ref_energies[:min_configs]
        gap_energies = [e[:min_configs] for e in gap_energies]
    
    # Calculate means and standard deviations
    means = []
    stds_real = []
    for i in range(0, len(ref_energies)):
        temp_list = []
        for a in range(0, len(gap_energies)):
            temp_list.append(gap_energies[a][i])
        means.append(np.mean(temp_list))
        stds_real.append(np.std(temp_list))
    
    # Calculate errors
    errors = means - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    mae = np.mean(np.abs(errors))
    
    # Calculate correlations
    #pearson_corr, pearson_p = pearsonr(stds_real, errors)
    #spearman_corr, spearman_p = spearmanr(stds_real, errors)
    
    # Plotting
    plt.figure(figsize=(10, 8))
    
    # Plot all committee members' predictions vs reference energies
    colors = plt.cm.viridis(np.linspace(0, 1, len(gap_energies)))
    for idx, energies in enumerate(gap_energies):
        # Ensure energies and ref_energies have the same length
        plot_len = min(len(energies), len(ref_energies))
        print(energies[:plot_len])
        plt.scatter(ref_energies[:plot_len], energies[:plot_len], alpha=0.5, s=20, 
                   color=colors[idx], label=f'Member {idx+1}' if idx < 10 else "")
    
    # Plot the mean predictions
    plot_len = min(len(means), len(ref_energies))
    plt.scatter(ref_energies[:plot_len], means[:plot_len], s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='red', label='Committee Mean')
    
    # Plot the perfect prediction line
    min_val = min(ref_energies[:plot_len])
    max_val = max(ref_energies[:plot_len])
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, label='Perfect Prediction')
    
    # Add text with statistics
    #textstr = f'MAE: {mae:.3f} kcal/mol\nPearson r={pearson_corr:.2f} (p={pearson_p:.3f})\nSpearman ρ={spearman_corr:.2f} (p={spearman_p:.3f})'
    #plt.gca().text(0.98, 0.02, textstr, transform=plt.gca().transAxes, 
    #               fontsize=10, verticalalignment='bottom', 
    #               horizontalalignment='right',
    #               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.xlabel('Reference Energy (kcal/mol)', fontsize=12)
    plt.ylabel('Predicted Energy (kcal/mol)', fontsize=12)
    plt.title(f'Committee Predictions vs Reference - {name}, MAE: {mae}', fontsize=14)
    plt.legend(loc='upper left', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'MACE_committee_diff_plot_{name}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"MAE: {mae:.3f} kcal/mol")
    print(f"Mean std dev: {np.mean(stds_real):.3f} kcal/mol")
    
    return (mae, stds_real, means, gap_energies)

def fit(folder, outfolder):
    for i in range(0,10):
        eval_mace(configs="test.xyz",
          model=f"{folder}/mace_run_{i}_run-123_stagetwo.model",
          output="./" + outfolder + "/MACE_committee" + str(i) + ".xyz")
        eval_mace(configs="validate.xyz",
          model=f"{folder}/mace_run_{i}_run-123_stagetwo.model",
          output="./" + outfolder + "/MACE_committee_validate" + str(i) + ".xyz")
        #print("Analyzing file")
        #mae, vars =analyze_committee(folder,test, "MACE_energy")
        #print("MAE: " + mae)
#fit("committeex", "committeexfitted")


def analyze_committee_mace(folder, test_file, ref_energy_key, name,full, amount, n_remove):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    vref_atoms = read(f"{folder}/MACE_committee_validate0.xyz", ":")
    print(len(ref_atoms))
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])  
    #print(len(ref_energies))
    gap_energies = []
    validate_energies = []
    vref_energies = np.array([a.info[ref_energy_key] for a in vref_atoms])
    dft_energies = []
    dft_error_estimate=1.5
    numbers = random.sample(range(0, full), amount)
    # Read all committee member predictions
    for filenumber in numbers:
        filename = f"MACE_committee_validate{str(filenumber)}.xyz"
        if filename.endswith(".xyz"):
            if 'validate'in filename:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.info["MACE_energy"] for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)
            filename = "MACE_committee" +str(filenumber) + ".xyz"
            if True:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.info["MACE_energy"] for a in gap_atoms])
                dftm_energies = np.array([a.info['hyd_energy(calc)'] for a in gap_atoms])
                if len(member_energies) != len(ref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(ref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                dft_energies.append(dftm_energies)
                gap_energies.append(member_energies)
                #filename = str(filenumber) + "validate.xyz"
                #print(filename + " read")
                #file_path = os.path.join(folder, filename)
                """gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.info['MACE_energy'] for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)"""
    
    # Ensure all committee members have the same length
    min_configs = min(len(e) for e in gap_energies)
    if min_configs < len(ref_energies):
        print(f"Trimming reference energies to {min_configs} configurations")
        ref_energies = ref_energies[:min_configs]
        gap_energies = [e[:min_configs] for e in gap_energies]
    
    # Calculate means and standard deviations
    means = []
    stds_real = []
    filtered_means =[]
    filtered_stds =[]
    filtered_gap_energies= []
    print(f"ref len: {len(ref_energies)}")
      # Number of outliers to remove

    for i in range(0, len(ref_energies)):
        temp_list = []
        for a in range(0, len(gap_energies)):
            temp_list.append(gap_energies[a][i])
    
        # Original statistics
        original_mean = np.mean(temp_list)
        means.append(original_mean)
        stds_real.append(np.var(temp_list))
    
        # Remove n_remove furthest predictions
        filtered_list = temp_list.copy()
        for _ in range(n_remove):
            if len(filtered_list) > 1:
                # Calculate distances from current mean
                current_mean = np.mean(filtered_list)
                distances = [abs(val - current_mean) for val in filtered_list]
                furthest_idx = distances.index(max(distances))

                filtered_list.pop(furthest_idx)
        filtered_gap_energies.append(filtered_list)
        # Filtered statistics
        filtered_mean = np.mean(filtered_list)
        filtered_var = np.var(filtered_list)
        filtered_means.append(filtered_mean)
        filtered_stds.append(filtered_var)
    unfiltered_means=means
    means = filtered_means
    stds_real = filtered_stds


    print(f"means len: {len(means)}")
    #print(len(ref_energies))
    # Calculate errors
    errors = means - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    mae = np.mean(np.abs(errors))
    #print(len(validate_energies))
    #print(len(validate_energies[0]))
    nc = len(gap_energies[0])
    vmeans = []
    vstds_real = []
    for i in range(0, len(validate_energies[0])):
        temp_list = []
        for a in range(0, len(validate_energies)):
            temp_list.append(validate_energies[a][i])
            #print(validate_energies[a][i])
        vmeans.append(np.mean(temp_list))
        vstds_real.append(np.var(temp_list))
    #print(vstds_real)

    #print(vstds_real)
    
    # Calculate errors
    verrors = vmeans - vref_energies
    verrors = [x for x in verrors if not np.isnan(x)]
    vmae = np.mean(np.abs(verrors))
    nc = 0
    alphasum = 0
    #print(verrors)
    #print(vstds_real)
    for i in range(0, len(verrors)):
        if (vstds_real[i]!=0):
            print(f"error: {verrors[i]}")
            print(f"var:{vstds_real[i]}")
            
            append= (verrors[i]**2)/(vstds_real[i])
            #if (append<10):
            alphasum += append
            nc +=1
            print(nc)
    print(alphasum)
    if nc==0:
        nc=2
    alpha2 = -(1/nc)+(nc-3)/(nc-1)*(1/nc)*alphasum
    print(alpha2)
    #alpha = math.sqrt(alpha2)
    # Calculate correlations
    #pearson_corr, pearson_p = pearsonr(stds_real, errors)
    #spearman_corr, spearman_p = spearmanr(stds_real, errors)
    vstds = []
    for i in range(0,len(stds_real)):
        vstds.append(stds_real[i]*alpha2)
    tot = 0
    inside = 0
    inside_unmod = 0
    for i in range (0, len(means)):
        tot += 1
        vertaus = vstds[i]
        if (means[i]-vertaus<=ref_energies[i]<=means[i]+vertaus):
            inside +=1
        if (means[i]-stds_real[i]<=ref_energies[i]<=means[i]+stds_real[i]):
            inside_unmod +=1
    
    modified_means = []
    modified_means2 = []
    upper_limits=[]
    lower_limits=[]

    for i in range(0, len(means)):
        print(means[i])
        print(ref_energies[i])
        print(filtered_gap_energies[i])
        upper_limits.append(max(filtered_gap_energies[i])-means[i])
        lower_limits.append(means[i]-min(filtered_gap_energies[i]))
    print(lower_limits)
    print(upper_limits)
    tot2 = 0
    insiderange = 0
    for i in range (0, len(means)):
        tot2 += 1
        if (means[i]-lower_limits[i]<=ref_energies[i]<=means[i]+upper_limits[i]):
            insiderange +=1
    # Plotting
   
    
    
    #print(len(means))
    #print(len(gap_energies))
    for i in range(0,len(means)):
        modified_means.append(dftm_energies[i] + dft_error_estimate**2/(dft_error_estimate**2 + stds_real[i]*alpha2)*means[i])
        modified_means2.append(dftm_energies[i] + dft_error_estimate**2/(dft_error_estimate**2 + vstds[i]*alpha2)*means[i])
    unmod_means=means
    means += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])
    #filtered_means += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])
    unmod_ref_energies =ref_energies
    ref_energies += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])
    errors2 = modified_means - ref_energies
    errors2 = [x for x in errors2 if not np.isnan(x)]
    mae2 = np.mean(np.abs(errors2))
    errors3 = dftm_energies - ref_energies
    errors3 = [x for x in errors3 if not np.isnan(x)]
    mae3 = np.mean(np.abs(errors3))
    errors4 = modified_means2 - ref_energies
    errors4 = [x for x in errors4 if not np.isnan(x)]
    mae4 = np.mean(np.abs(errors4))
    rmselist = []

    
    for i in errors3:
        rmselist.append(i**2)
    rmse=np.mean(rmselist)
    rmse = math.sqrt(rmse)    

    #print(len(means))
    #print(len(modified_means))
    #print(vstds)
    #print(vstds_real)

    plt.figure(figsize=(10, 8))
    
    # Plot all committee members' predictions vs reference energies
    colors = plt.cm.viridis(np.linspace(0, 1, len(gap_energies)))
    for i in range(0,len(gap_energies)):
        for a in range(0,len(gap_energies[0])):
            gap_energies[i][a] += dft_energies[i][a] 
    for idx, energies in enumerate(gap_energies):
        # Ensure energies and ref_energies have the same length
        plot_len = min(len(energies), len(ref_energies))
        #print(energies[:plot_len])
        plt.scatter(ref_energies[:plot_len], energies[:plot_len], alpha=0.5, s=20, 
                   color=colors[idx])
        
    
    # Plot the mean predictions
    plot_len = min(len(means), len(ref_energies))
    #print(len(means))
    #print(len(modified_means))
    print(len(gap_energies))
    plt.scatter(ref_energies[:plot_len], means[:plot_len], s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='red', label=f'Committee Mean, MAE = {mae:.2f} kcal/mol')
    #print("succe")
    plt.scatter(ref_energies[:plot_len], modified_means, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='blue', label=f'Modified committee Mean, MAE={mae2:.2f} kcal/mol')
    plt.scatter(ref_energies[:plot_len], dftm_energies, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='green', label=f'Calculated baseline, MAE={mae3:.2f} kcal/mol')
    plt.scatter(ref_energies[:plot_len], modified_means2, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='yellow', label=f'Modified committee Mean (modified var), MAE={mae4:.2f} kcal/mol')
    
    plt.errorbar(
        ref_energies, means,
        yerr=stds_real,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='red',
        alpha=0.7,
        label=f'Variance, inside%: {inside_unmod/tot*100:.2f} '
    )

    plt.errorbar(
        ref_energies, means,
        yerr=vstds,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='blue',
        alpha=0.7,
        label=f'Modified variance, inside%: {inside/tot*100:.2f}'
    )

    plt.errorbar(
        ref_energies, means,
        yerr=np.array([lower_limits,upper_limits]),
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='green',
        alpha=0.7,
        label=f'Prediction range, inside%: {insiderange/tot2*100:.2f}'
    )
    
    # Plot the perfect prediction line
    min_val = min(ref_energies[:plot_len])
    max_val = max(ref_energies[:plot_len])
    plt.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.7, label='Perfect Prediction')
    
    # Add text with statistics
    #textstr = f'MAE: {mae:.3f} kcal/mol\nPearson r={pearson_corr:.2f} (p={pearson_p:.3f})\nSpearman ρ={spearman_corr:.2f} (p={spearman_p:.3f})'
    #plt.gca().text(0.98, 0.02, textstr, transform=plt.gca().transAxes, 
    #               fontsize=10, verticalalignment='bottom', 
    #               horizontalalignment='right',
    #               bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.xlabel('Reference Energy (kcal/mol)', fontsize=16)
    plt.ylabel('Predicted Energy (kcal/mol)', fontsize=16)
    plt.title(f'Committee Predictions vs Reference', fontsize=16)
    plt.legend(loc='upper left', fontsize='large', ncol=1, framealpha = 0.4)
    #plt.grid(True, alpha=0.3)
    
    plt.savefig(f'committee{name}std.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"RMSE: {rmse}")
    #plt.show()
    
    print(f"MAE: {mae:.3f} kcal/mol")
    print(f"Mean std dev: {np.mean(stds_real):.3f} kcal/mol")
    
    return (mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, float(inside)/tot, np.array([lower_limits,upper_limits]))

analyze_committee_mace("MACE_committee", "MACE_committee/MACE_committee0.xyz", "e_diff", "MACE_diff",10, 10, 0)
#mae,vars_, inside_percentage= analyze_committee("committee", "test.xyz", "energy_exp",0, "jee")
#print(inside_percentage)


"""for i in range(0,10):
    eval_mace(configs="test.xyz",
          model=f"mace_diffparam/mace_models_{i}/mace_run_{i}_run-123_stagetwo.model",
          output=f"maceediff_fit/{i}.xyz")
    eval_mace(configs="test.xyz",
          model=f"mace_diffparam/mace_models_{i}/mace_run_{i}_run-123_stagetwo.model",
          output=f"maceediff_fit/{i}validate.xyz")"""
#    analyze_committee("committee", "test.xyz", "energy_exp", i)
#compare_discard("diffparam_fitted", "test.xyz", "e_diff")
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
