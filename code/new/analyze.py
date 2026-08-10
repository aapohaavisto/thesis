import os
import numpy as np
import matplotlib.pyplot as plt
from ase.io import read
import pickle
import time
import math
import random
import subprocess

def wait_for_file(filename, timeout=30, check_nonempty=True):
    """
    Wait until a file exists (and optionally is non-empty).
    
    Parameters
    ----------
    filename : str
        Path to the file to wait for.
    timeout : float
        Maximum number of seconds to wait.
    check_nonempty : bool
        If True, also wait until file size > 0.
    """
    start_time = time.time()
    while True:
        if os.path.exists(filename):
            if not check_nonempty or os.path.getsize(filename) > 0:
                return
        if time.time() - start_time > timeout:
            raise RuntimeError(f"File {filename} did not appear within {timeout} seconds")
        time.sleep(0.1)  # wait 100 ms before checking again

def analyze(folder, test_file, ref_energy_key):
#folder = "quip_tests_real"
# test_file = "test.xyz"
   #ref_energy_key = "energy_exp"     # change if needed
    gap_energy_key = "energy"         # GAP energy key
    ref_atoms = read(test_file, ":")

    if len(ref_atoms) > 0:
        print(f"Keys in first structure: {ref_atoms[0].info.keys()}")
        print(f"Full info dict: {ref_atoms[0].info}")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
    gap_energies=[]
    for filename in os.listdir(folder):
        print(filename + " read")
        if not filename.endswith(".xyz"):
            continue
        file_path = os.path.join(folder, filename)
        gap_atoms = read(file_path, ":")
        gap_energies.append(np.array([a.info['MACE_energy'] for a in gap_atoms]))
    means = []
    vars_ = []
    for i in range (0,len(ref_energies)):
        mean_sum = 0
        for a in range (0,len(gap_energies)):
            mean_sum += gap_energies[a][i]
        means.append(mean_sum/float(len(gap_energies)))
        variance_sum=0
        for a in range (0,len(gap_energies)):
            variance_sum += abs(gap_energies[a][i]-means[i])**2
        vars_.append(variance_sum/float(len(gap_energies)))

    means = np.array(means)   # now actual std devs

    errors = means - ref_energies
    errors = [x for x in errors if not np.isnan(x)]

    mae = np.mean(np.abs(errors))
    var = np.mean(np.abs(vars_))
    error_std = np.std(errors, ddof=1)

    
    
    return (mae,var)

def analyzeOne(quip_file, test_file, ref_energy_key):
#folder = "quip_tests_real"
# test_file = "test.xyz"
   #ref_energy_key = "energy_exp"     # change if needed
    print("Analyzing file:" + test_file )
    gap_energy_key = "energy"         # GAP energy key
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
    #wait_for_file(quip_file)
    gap_atoms = read(quip_file, ":")
    gap_energies=np.array([a.info['MACE_energy'] for a in gap_atoms])
    errors = gap_energies - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    std = np.var(gap_energies)

    mae = np.mean(np.abs(errors))
    print(mae)

    
    return (mae, std)

def analyzeOne2(xml_file, test_file, ref_energy_key):
#folder = "quip_tests_real"
# test_file = "test.xyz"
   #ref_energy_key = "energy_exp"     # change if needed
    print("Analyzing file:" + test_file )
    gap_energy_key = "energy"         # GAP energy key
    quip_file = "quip.xyz"
    command = "quip E=T F=T atoms_filename="+test_file+ " param_filename=" + xml_file +" | grep AT | sed 's/AT//' > ./"+ quip_file
    print(command)
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    ref_atoms = read(test_file, ":")
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
    #wait_for_file(quip_file)
    gap_atoms = read(quip_file, ":")
    gap_energies=np.array([a.get_total_energy() for a in gap_atoms])
    errors = gap_energies - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    std = np.var(gap_energies)

    mae = np.mean(np.abs(errors))
    print(mae)

    
    return (mae, std)


    

def analyze_committee(folder, test_file, ref_energy_key, name,full, amount, n_remove):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    vref_atoms = read(f"{folder}/0validate.xyz", ":")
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
        filename = str(filenumber) + "validate.xyz"
        if filename.endswith(".xyz"):
            if 'validate'in filename:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)
            filename = str(filenumber) + ".xyz"
            if True:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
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



def analyze_committee_nomean(folder, test_file, ref_energy_key, name,full, amount, n_remove):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    vref_atoms = read(f"{folder}/0validate.xyz", ":")
    print(len(ref_atoms))
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])  
    #print(len(ref_energies))
    gap_energies = []
    validate_energies = []
    vref_energies = np.array([a.info[ref_energy_key] for a in vref_atoms])
    dft_energies = []
    dft_error_estimate=1.5
    numbers = random.sample(range(0, full), amount)
    print(numbers)
    # Read all committee member predictions
    for filenumber in numbers:
        filename = str(filenumber) + ".xyz"
        if filename.endswith(".xyz"):
            if filename.endswith("validate.xyz"):
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)
            else:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                if len(member_energies) != len(ref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(ref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                gap_energies.append(member_energies)
                filename = str(filenumber) + "validate.xyz"
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                    #    ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)
    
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
    filtered_gap_energies=[]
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
    
        # Filtered statistics
        filtered_mean = np.mean(filtered_list)
        filtered_var = np.std(filtered_list)
        filtered_gap_energies.append(filtered_list)
        filtered_means.append(filtered_mean)
        filtered_stds.append(filtered_var)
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
        vstds_real.append(np.std(temp_list))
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
            print(f"std:{vstds_real[i]}")
            
            append= (verrors[i]**2)/(vstds_real[i]**2)
            #if (append<10):
            alphasum += append
            nc +=1
            print(nc)
    print(alphasum)
    alpha2 = -1/nc+(nc-3)/(nc-1)*(1/nc)*alphasum
    print(alpha2)
    alpha = math.sqrt(alpha2)
    # Calculate correlations
    #pearson_corr, pearson_p = pearsonr(stds_real, errors)
    #spearman_corr, spearman_p = spearmanr(stds_real, errors)
    vstds = []
    upper_limits=[]
    lower_limits=[]
    for i in range(0,len(stds_real)):
        vstds.append(stds_real[i]*alpha2)
    tot = 0
    inside = 0 
    for i in range (0, len(means)):
        tot += 1
        if (means[i]-np.sqrt(vstds[i])<=ref_energies[i]<=means[i]+np.sqrt(vstds[i])):
            inside +=1
    for i in range(0, len(means)):
        #print(means[i])
        #print(ref_energies[i])
        #print(filtered_gap_energies[i])
        upper_limits.append(max(filtered_gap_energies[i])-means[i])
        lower_limits.append(means[i]-min(filtered_gap_energies[i]))
    #print(lower_limits)
    #print(upper_limits)
    tot2 = 0
    insiderange = 0
    for i in range (0, len(means)):
        tot2 += 1
        if (means[i]-lower_limits[i]<=ref_energies[i]<=means[i]+upper_limits[i]):
            insiderange +=1
    # Plotting
    modified_means = []
    modified_means2 = []
    #print(len(means))
    #print(len(gap_energies))
    


    #print(len(means))
    #print(len(modified_means))
    #print(vstds)
    #print(vstds_real)

    plt.figure(figsize=(10, 8))
    
    # Plot all committee members'vs reference energies
    colors = plt.cm.viridis(np.linspace(0, 1, len(gap_energies)))

    for idx, energies in enumerate(gap_energies):
        # Ensure energies and ref_energies have the same length
        plot_len = min(len(energies), len(ref_energies))
        #print(energies[:plot_len])
        plt.scatter(ref_energies[:plot_len], energies[:plot_len], alpha=0.5, s=20, 
                   color=colors[idx], label=f'Member {idx+1}' if idx < 10 else "")
    
    # Plot the mean predictions
    plot_len = min(len(means), len(ref_energies))
    #print(len(means))
    #print(len(modified_means))
    print(len(gap_energies))
    plt.scatter(ref_energies[:plot_len], means[:plot_len], s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='red', label=f'Committee Mean, MAE = {mae}')
    #print("succe")
    
    plt.errorbar(
        ref_energies, means,
        yerr=stds_real,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='red',
        alpha=0.7,
        label='Variance'
    )

    """plt.errorbar(
        ref_energies, means,
        yerr=vstds,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='blue',
        alpha=0.7,
        label='Rescaled variance'
    )"""

    print(f"alpha: {alpha2}")
    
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
    plt.title(f'Committee Predictions vs Reference', fontsize=14)
    plt.legend(loc='upper left', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'committee{name}.png', dpi=300, bbox_inches='tight')
    plt.close()
    #plt.show()
    
    print(f"MAE: {mae:.3f} kcal/mol")
    print(f"Mean std dev: {np.mean(stds_real):.3f} kcal/mol")
    
    return (mae, stds_real, means, gap_energies, errors, vstds, float(inside)/tot, np.array([lower_limits,upper_limits]))

def analyze_committee_nomod(folder, test_file, ref_energy_key, name):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    print(len(ref_atoms))
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])  
    print(len(ref_energies))
    gap_energies = []

    
    # Read all committee member predictions
    for filename in os.listdir(folder):
        if filename.endswith(".xyz")and not filename.endswith("validate.xyz"):
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                #dftm_energies = np.array([a.info['hyd_energy(calc)'] for a in gap_atoms])
                if len(member_energies) != len(ref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(ref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    #min_len = min(len(member_energies), len(ref_energies))
                    #member_energies = member_energies[:min_len]
                    #if len(gap_energies) == 0:  # Only trim ref_energies once
                        #ref_energies = ref_energies[:min_len]
                gap_energies.append(member_energies)
    
    # Ensure all committee members have the same length
    """ min_configs = min(len(e) for e in gap_energies)
    if min_configs < len(ref_energies):
        print(f"Trimming reference energies to {min_configs} configurations")
        ref_energies = ref_energies[:min_configs]
        gap_energies = [e[:min_configs] for e in gap_energies]"""
    
    # Calculate means and standard deviations
    means = []
    stds_real = []
    print(len(gap_energies[0]))
    for i in range(0, len(ref_energies)):
        temp_list = []
        for a in range(0, len(gap_energies)):
            temp_list.append(gap_energies[a][i])
        means.append(np.mean(temp_list))
        stds_real.append(np.var(temp_list))
    #print(len(means))
    #print(len(ref_energies))
    # Calculate errors
    errors = means - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    mae = np.mean(np.abs(errors))
    #print(len(validate_energies))
    #print(len(validate_energies[0]))
    #print(verrors)
    #print(vstds_real)

    #print(len(means))
    #print(len(gap_energies))
    #means += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms]) 
    #ref_energies += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])
    #print(len(means))
    #print(len(modified_means))
    #print(vstds)
    #print(vstds_real)

    plt.figure(figsize=(10, 8))
    
    # Plot all committee members' predictions vs reference energies
    colors = plt.cm.viridis(np.linspace(0, 1, len(gap_energies)))
    """for i in range(0,len(gap_energies[0])):
        for a in range(0,len(gap_energies)):
            gap_energies[a][i] += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])[i] """
    for idx, energies in enumerate(gap_energies):
        # Ensure energies and ref_energies have the same length
        plot_len = min(len(energies), len(ref_energies))
        #print(energies[:plot_len])
        plt.scatter(ref_energies[:plot_len], energies[:plot_len], alpha=0.5, s=20, 
                   color=colors[idx])
    
    # Plot the mean predictions
    #plot_len = min(len(means), len(ref_energies))
    #print(len(means))
    #print(len(modified_means))
    #print(len(ref_energies))
    print(len(means))
    plt.scatter(ref_energies, means, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='red', label=f'Committee Mean, MAE = {mae:.2f}')
    #print("succe")
    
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
    plt.legend(loc='upper left', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'test{name}.png', dpi=300, bbox_inches='tight')
    #plt.show()
    plt.close()
    
    print(f"MAE: {mae:.3f} kcal/mol")
    print(f"Mean std dev: {np.mean(stds_real):.3f} kcal/mol")
    
    return (mae, stds_real, means, gap_energies, errors)


def analyze_committee_absolute(folder, test_file, ref_energy_key, name):
    print("analyzing committee")
    #gap_energy_key = "e_diff"         # MACE energy key
    ref_atoms = read(test_file, ":")
    vref_atoms = read(f"{folder}/0validate.xyz", ":")
    #print(len(ref_atoms))
    ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])  
    #print(len(ref_energies))
    gap_energies = []
    validate_energies = []
    print(f"Available keys in vref_atoms[0].info: {vref_atoms[0].info.keys()}")
    vref_energies = np.array([a.info[ref_energy_key] for a in vref_atoms])
    dft_energies = []
    dft_error_estimate=1.5
    
    # Read all committee member predictions
    for filename in os.listdir(folder):
        if filename.endswith(".xyz"):
            if filename.endswith("validate.xyz"):
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                if len(member_energies) != len(vref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(vref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    min_len = min(len(member_energies), len(ref_energies))
                    member_energies = member_energies[:min_len]
                    if len(gap_energies) == 0:  # Only trim ref_energies once
                        ref_energies = ref_energies[:min_len]
                validate_energies.append(member_energies)
            else:
                print(filename + " read")
                file_path = os.path.join(folder, filename)
                gap_atoms = read(file_path, ":")
                # Make sure we have the same number of atoms as ref_energies
                member_energies = np.array([a.get_total_energy() for a in gap_atoms])
                dftm_energies = np.array([a.info['hyd_energy(calc)'] for a in gap_atoms])
                if len(member_energies) != len(ref_energies):
                    print(f"Warning: {filename} has {len(member_energies)} configurations, but reference has {len(ref_energies)}")
                    # Trim or pad as needed - here we'll trim to the smaller size
                    min_len = min(len(member_energies), len(ref_energies))
                    member_energies = member_energies[:min_len]
                    if len(gap_energies) == 0:  # Only trim ref_energies once
                        ref_energies = ref_energies[:min_len]
                dft_energies.append(dftm_energies)
                gap_energies.append(member_energies)
    
    # Ensure all committee members have the same length
    """min_configs = min(len(e) for e in gap_energies)
    if min_configs < len(ref_energies):
        print(f"Trimming reference energies to {min_configs} configurations")
        ref_energies = ref_energies[:min_configs]
        gap_energies = [e[:min_configs] for e in gap_energies]"""
    
    # Calculate means and standard deviations
    means = []
    stds_real = []
    print(f"ref len: {len(ref_energies)}")
    for i in range(0, len(ref_energies)):
        temp_list = []
        for a in range(0, len(gap_energies)):
            temp_list.append(gap_energies[a][i])
        means.append(np.mean(temp_list))
        stds_real.append(np.var(temp_list))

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
            print(f"std:{vstds_real[i]}")
            
            append= (verrors[i]**2)/(vstds_real[i]**2)
            #if (append<10):
            alphasum += append
            nc +=1
            print(nc)
    print(alphasum)
    alpha2 = -1/nc+(nc-3)/(nc-1)*1/nc*alphasum
    print(alpha2)
    alpha = math.sqrt(alpha2)
    # Calculate correlations
    #pearson_corr, pearson_p = pearsonr(stds_real, errors)
    #spearman_corr, spearman_p = spearmanr(stds_real, errors)
    vstds = []
    for i in range(0,len(stds_real)):
        vstds.append(stds_real[i]*alpha2)
    # Plotting
    modified_means = []
    modified_means2 = []

    #print(len(means))
    #print(len(gap_energies))
    for i in range(0,len(means)):
        modified_means.append(dftm_energies[i] + dft_error_estimate**2/(dft_error_estimate**2 + stds_real[i]*alpha2)*means[i])
    for i in range(0,len(means)):
        modified_means2.append(dftm_energies[i] + dft_error_estimate**2/(dft_error_estimate**2 + vstds[i]*alpha2)*means[i])
    #means += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms]) 
    #ref_energies += np.array([a.info["hyd_energy(calc)"] for a in ref_atoms])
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
                   color=colors[idx], label=f'Member {idx+1}' if idx < 10 else "")
    
    # Plot the mean predictions
    plot_len = min(len(means), len(ref_energies))
    #print(len(means))
    #print(len(modified_means))
    print(len(gap_energies))
    plt.scatter(ref_energies[:plot_len], means[:plot_len], s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='red', label=f'Committee Mean, MAE = {mae}')
    #print("succe")
    plt.scatter(ref_energies[:plot_len], modified_means, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='blue', label=f'Modified committee Mean (Var), MAE={mae2}')
    plt.scatter(ref_energies[:plot_len], dftm_energies, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='green', label=f'Calculated baseline, MAE={mae3}')
    plt.scatter(ref_energies[:plot_len], modified_means2, s=80, marker='o', 
                edgecolors='black', linewidths=1.5, 
                zorder=3, color='yellow', label=f'Modified committee Mean (modified var), MAE={mae4}')
    
    plt.errorbar(
        ref_energies, means,
        yerr=stds_real,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='red',
        alpha=0.7,
        label='Variance'
    )

    plt.errorbar(
        ref_energies, modified_means,
        yerr=vstds,
        fmt='none',          # don't draw markers again
        capsize=8,           # different cap size helps visibility
        ecolor='blue',
        alpha=0.7,
        label='Rescaled variance'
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
    
    plt.xlabel('Reference Energy (kcal/mol)', fontsize=12)
    plt.ylabel('Predicted Energy (kcal/mol)', fontsize=12)
    #plt.title(f'Committee Predictions vs Reference', fontsize=14)
    plt.legend(loc='upper left', fontsize=8, ncol=2)
    plt.grid(True, alpha=0.3)
    
    plt.savefig(f'MAE_committee_diff_plot_{name}_real.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"RMSE: {rmse}")
    #plt.show()
    
    print(f"MAE: {mae:.3f} kcal/mol")
    print(f"Mean std dev: {np.mean(stds_real):.3f} kcal/mol")
    
    return (mae, stds_real, means, gap_energies, errors,vstds)

"""tba=[]
dba=[]
tra=[]
dra=[]
for i in range(10,110,10):
    drafolder=f"bootstrape_diff{i}"
    trafolder=f"bootstrapenergy_exp{i}"
    dbafolder=f"partitione_diff{i}"
    tbafolder=f"partitionenergy_exp{i}"
    a, temp,x,y,z=analyze_committee_nomod(tbafolder, "test.xyz", "energy_exp", "tba")
    tba.append(np.mean(temp))
    a, temp,x,y,z=analyze_committee_nomod(dbafolder, "test.xyz", "e_diff", "dba")
    dba.append(np.mean(temp))
    a, temp,x,y,z=analyze_committee_nomod(trafolder, "test.xyz", "energy_exp", "tra")
    tra.append(np.mean(temp))
    a, temp,x,y,z=analyze_committee_nomod(drafolder, "test.xyz", "e_diff", "dra")
    dra.append(np.mean(temp))
    print(np.mean(temp))
plt.figure()
values = [10,20,30,40,50,60,70,80,90,100]
plt.plot(values, dba, label="learning delta function, balanced subsets")
plt.plot(values, tba, label="learning total function, balanced subsets")
plt.plot(values, dra, label="learning delta function, random subsets")
plt.plot(values, tra, label="learning total function, random subsets")
plt.ylabel('Mean variance (kcal/mol)²', fontsize=16)
plt.xlabel('Percentage in a bootstrap', fontsize = 16)
plt.title('Mean variance', fontsize = 16)
plt.legend(loc='upper right', fontsize='small')
plt.savefig("compare_std")
plt.show()"""
"""savefolder = "comparesparsenew/"
for i in range(0,10):
    quip_prefix = ""
    gap_name=f"sparse_compare90/quip_{i}.xyz"
    command = "quip E=T F=T atoms_filename=test.xyz param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + ".xyz"
    print(command)
    result = subprocess.run(command, shell=True, capture_output=True, text=True)
    command = "quip E=T F=T atoms_filename=validate1.xyz param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + "validate.xyz"
    print(command)
    result = subprocess.run(command, shell=True, capture_output=True, text=True)"""
#analyze_committee("sparse_compare90", "test.xyz", "e_diff", "sparse_compare",10, 10, 0)
#analyze_committee("savefolder90", "test.xyz", "e_diff", "sparse2",10, 10, 0)
#mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside =analyze_committee("committeexfitted/", "../mace/test.xyz","e_diff","bigi",10,10,0)
#mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside =analyze_committee("bigfolder", "test.xyz","e_diff","",100,100,0)


#print(inside)
#analyze("bootpercentage10", "../data/schrodinger.xyz", "bootpercentage10_mace_off_fig","energy_exp")
#analyzeOne("test_gap", "test.xyz", "e_diff")
#analyze_committee("bigfolder", "test.xyz", "e_diff", "", 100, 100, 0)

#compare_committees("../data/test.xyz","energy_exp")
#plt.figure()
#mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside = analyze_committee("bigfolder", "test.xyz", "e_diff", "", 100, 0)
#print(inside)
"""maes = []
mod_maes = []
insides = []
xs = range(0,101)
for i in xs:
    mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside, array = analyze_committee("bigfolder/", "test.xyz", "e_diff", "", 100,100, i)
    maes.append(mae)
    insides.append(inside*100)
    mod_maes.append(mae2)
fig, ax1 = plt.subplots(figsize=(10, 6))

# Plot MAE on left axis (kcal/mol)
color1 = 'blue'
ax1.plot(xs, maes, marker='o', color=color1, linewidth=2, label='MAE')
ax1.plot(xs, mod_maes, marker='o', color='red', linewidth=2, label='MAE(modified)')
ax1.set_xlabel('% of predictions discarded', fontsize=16)
ax1.set_ylabel('MAE (kcal/mol)', color=color1, fontsize=16)
ax1.tick_params(axis='y', labelcolor=color1)
ax1.grid(True, alpha=0.3)

# Create secondary axis (right - Inside percentage)
ax2 = ax1.twinx()
color2 = 'green'
ax2.plot(xs, insides, marker='s', color=color2, linewidth=2, label='Inside')
ax2.set_ylabel('Inside (%)', color=color2, fontsize=16)
ax2.tick_params(axis='y', labelcolor=color2)

# Add title and legend
#plt.title('MAE and Inside vs Parameter')

# Combine legends from both axes
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='best', fontsize=16)

plt.tight_layout()
plt.savefig("mae_inside_dual_axis.png", dpi=300)
plt.show()"""

"""for i in ["partitionenergy_exp", "partitione_diff", "bootstrapenergy_exp", "bootstrape_diff"]:
    maes=[]
    stds=[]
    values = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    if (i[-1] == "p"):
            l = "absolute"
            te = "e_diff"
    else:
        l = "delta"
        te = "energy_exp"
    if (i[0] == "p"):
        b = "balanced"
    else:
        b = "random"
    for a in range(10,110, 10):
        mae, std = analyze(i+str(a), "test.xyz", te)
        stds.append(np.mean(std))
        maes.append(mae)
    plt.plot(values, stds, label=f"learning {l} function, {b} subsets")    
plt.ylabel(r'Mean variance (kcal/mol)$^2$')
plt.xlabel('Percentage in a bootstrap')
plt.title('Mean variance')
plt.legend(loc='upper right', fontsize='small')
plt.savefig("compare_std")
plt.show()"""

#mae, stds_real, means, gap_energies, errors, vstds, inside, ranges = analyze_committee_nomean("diffparamdist2.save", "test_big.xyz", "energy2", "",10,10, 5)
"""plt.figure(figsize=(10, 6))
print(len(vstds))
rangereal = []
for i in range(0, len(ranges[0])):
    if errors[i]<0:
        rangereal.append(ranges[1][i])
    else:
        rangereal.append(ranges[0][i])

abs_errors = [abs(i) for i in errors]
# Add some padding (10% above max value)
max_x = max(abs_errors)
padding = max_x * 0.1

plt.xlim(0, max_x + padding)
# Plot both standard deviations vs errors
plt.scatter(abs_errors, stds_real, label='variance', alpha=0.6, s=20)
plt.scatter(abs_errors, vstds, label='modified variance', alpha=0.6, s=20)
plt.scatter(abs_errors, rangereal, label='committee range', alpha=0.6, s=20)
x_line = np.linspace(min(errors), max(errors), 100)
plt.plot(x_line, x_line, 'k--', linewidth=2, label='y = x', alpha=0.7)

# Add y = -x line (anti-diagonal)
#plt.plot(x_line, -x_line, 'k:', linewidth=2, label='y = -x', alpha=0.7)

# Labels and legend
pAdd some padding (10% above max value)
padding = max_y * 0.1

plt.ylim(0, max_y + padding)
# Plot both standard deviations vs errors
plt.scatter(errors, stds_real, label='variance', alpha=0.6, s=20)
plt.scatter(errors, vstds, label='modified variance', alpha=0.6, s=20)
x_line = np.linspace(min(errors), max(errors), 100)
plt.plot(x_line, x_line, 'k--', linewidth=2, label='y = x', alpha=0.7)

# Add y = -x line (anti-diagonal)
plt.plot(x_line, -x_line, 'k:', linewidth=2, label='y = -x', alpha=0.7)

# Labels and legend
plt.xlabel('Error of committee prediction, kcal/mol', fontsize=16)
plt.ylabel('Variance of committee, kcal/mol', fontsize=16)
plt.title(f'Variances vs Errors', fontsize=14)
plt.legend(fontsize=16, framealpha = 0.7)
plt.grid(True, alpha=0.3)
plt.savefig("tempx2")

plt.show()lt.xlabel('Error of committee prediction, kcal/mol', fontsize=16)
plt.ylabel('Variance of committee, kcal/mol', fontsize=16)
plt.title(f'Variances vs Errors', fontsize=16)
plt.legend(fontsize=16)
plt.grid(True, alpha=0.3)
plt.savefig("modstd-corr_big2")

plt.show()"""

















"""mae, mae2,stds_real, means, modmeans, gap_energies, errors, vstds, inside, ranges = analyze_committee("diffparam.save7", "diffparam.save7/0.xyz", "e_diff", "",10,10, 0)
rangereal = []
for i in range(0, len(ranges[0])):
    if errors[i]<0:
        rangereal.append(ranges[1][i])
    else:
        rangereal.append(ranges[0][i])
abs_errors = [abs(i) for i in errors]
plt.figure(figsize=(10, 6))

max_y = max(stds_real)

# Add some padding (10% above max value)
padding = max_y * 0.1

plt.ylim(0, max_y + padding)
# Plot both standard deviations vs errors
plt.scatter(abs_errors, stds_real, label='variance', alpha=0.6, s=20)
plt.scatter(abs_errors, vstds, label='modified variance', alpha=0.6, s=20)
plt.scatter(abs_errors, rangereal, label='committee range', alpha=0.6, s=20)
x_line = np.linspace(min(abs_errors), max(abs_errors), 100)
plt.plot(x_line, x_line, 'k--', linewidth=2, label='y = x', alpha=0.7)

# Add y = -x line (anti-diagonal)
#plt.plot(x_line, -x_line, 'k:', linewidth=2, label='y = -x', alpha=0.7)

# Labels and legend
plt.xlabel('Error of committee prediction, kcal/mol', fontsize=16)
plt.ylabel('Variance of committee, kcal/mol', fontsize=16)
plt.title(f'Variances vs Errors', fontsize=14)
plt.legend(fontsize=16)
plt.grid(True, alpha=0.3)
plt.savefig("t")

plt.show()"""

""""mae, mae2, stds_real, means, modmean, gap_energies, errors, vstds, inside, ranges = analyze_committee("diffparam.save/", "active_test.xyz", "e_diff", "",10,10, 0)

plt.figure(figsize=(10, 6))

max_y = max(stds_real)

# """

"""plt.figure(figsize=(10, 6))

xs = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]
#ys = [0.95,0.77,0.87,0.65,0.70,0.57,0.69,0.58,0.55,0.60]
ys = [0.655,0.635,0.598,0.578,0.582,0.639,0.557,0.597,0.563,0.579]
# Add some padding (10% above max value)

# Plot both standard deviations vs errors
plt.plot(xs, ys, marker='o')

# Add y = -x line (anti-diagonal)
#plt.plot(x_line, -x_line, 'k:', linewidth=2, label='y = -x', alpha=0.7)

# Labels and legend
plt.xlabel('Fraction of training data in committee members', fontsize=16)
plt.ylabel('Mean absolute error (kcal/mol)', fontsize=16)
plt.title(f'MAE vs training set size', fontsize=16)
plt.savefig("MACEdelt")

plt.show()"""