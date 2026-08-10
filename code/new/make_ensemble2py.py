import subprocess
import re
import random
import periodictable
import pickle
from ase import Atoms
from ase.calculators.emt import EMT
#from gpaw import GPAW,FermiDirac
from ase.io import read, write
from analyze import analyze, analyzeOne, analyze_committee, analyze_committee_nomod
import matplotlib.pyplot as plt
import numpy as np
import math
from dataclasses import dataclass
from typing import List
#from partition import partition
import os


@dataclass
class SoapTurboParams:
    sparse_method: str
    sparse_files: List[str]
    default_sigma: List[int]
    species_n: int
    l_max: int
    n_max: int
    alpha_max: List[int]
    atom_sigma_r: List[float]
    atom_sigma_t: List[float]
    rcut_hard: float
    rcut_soft: float
    central_weight: List[float]
    zeta: int
    delta: float
    amplitude_scaling: List[float]
    species_Z: List[int]
    add_species: List[int]
    basis: str
    radial_enhancement: int
    atom_sigma_r_scaling: List[float]
    atom_sigma_t_scaling: List[float]
    bonding_hard: List[float]
    bonding_soft: List[float]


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
    gap_energies=np.array([a.get_total_energy() for a in gap_atoms])
    errors = gap_energies - ref_energies
    errors = [x for x in errors if not np.isnan(x)]
    std = np.var(gap_energies)

    mae = np.mean(np.abs(errors))
    print(mae)

    
    return (mae, std)

gap_params = SoapTurboParams(
    sparse_method = random,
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
    zeta=2,
    delta=0.2,
    amplitude_scaling=[1.0],
    species_Z=[6, 8, 1, 17, 7, 53, 16, 15, 9, 35],
    add_species=[1],
    basis="poly3",
    radial_enhancement=1,
    atom_sigma_r_scaling=[1.0],
    atom_sigma_t_scaling=[1.0],
    bonding_hard=None,  # Actual values
    bonding_soft=None  # Actual values
)
old_gap_params = SoapTurboParams(
    sparse_method = random,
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
    zeta=2,
    delta=0.2,
    amplitude_scaling=[1.0],
    species_Z=[6, 8, 1, 17, 7, 53, 16, 15, 9, 35],
    add_species=[1],
    basis="poly3",
    radial_enhancement=1,
    atom_sigma_r_scaling=[1.0],
    atom_sigma_t_scaling=[1.0],
    bonding_hard=[2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5, 2.5],  # Actual values
    bonding_soft=[1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5]   # Actual values
)
def create_soap_turbo_params(**kwargs) -> SoapTurboParams:
    """
    Initialize a SoapTurboParams object with all required fields.
    All parameters must be passed as keyword arguments.
    """
    return SoapTurboParams(**kwargs)

    train_file="train.xyz"
    #define hyperparameters here:
    sigma = 1
    zeta = 2

    treshold_descriptors = 100
    #Load in another Python program
    descriptor_list = []
    with open("my_list.pkl", "rb") as f:
        descriptor_list = pickle.load(f)
    print (len(descriptor_list))



    # get a list of the atoms in the training file:
    elements = []

    with open(train_file,"r") as t:
        for x in t:
            m = re.match(r'^([A-Za-z]{1,2}) ', x)
            if m:
                symbol = m.group(1)
                elements.append(symbol)
            # do something with `symbol`
    elements = list(set(elements))
    print(elements)
    elements_by_num =[]
    for i in elements:
        element = periodictable.elements.symbol(i)
        elements_by_num.append(element.number)
    print(elements_by_num)

def train_model(gap_name: str, train_file: str, energy_key, sparse_method):
    gap_string= "gap_fit energy_parameter_name="+ energy_key+" do_copy_at_file=F sparse_separate_file=T gp_file=" + gap_name +" at_file="+ train_file +" default_sigma={0.1 0.04 0 0} gap={"
    element_energy_string = "e0=0"

    atoms_list = read(train_file, index=":")

    if atoms_list[0].info:
            print(f"  info keys: {list(atoms_list[0].info.keys())}")
            for key, value in atoms_list[0].info.items():
                print(f"    {key}: {value}")
    else:
        print("  No info dictionary entries")

    #create the gap-string
    print(len(descriptor_list))
    for i in range(0, len(descriptor_list)):
        sparse_filename,dimensions, n_sparse, descriptor_text, output_filename = descriptor_list[i]
        # 1️⃣ Change sparse_method
        s = re.sub(r'sparse_file=[^\s]+', '', descriptor_list[i][3]).strip()
        if (sparse_method == "file"):
            if ("central_index=4" in descriptor_list[i][3].strip()):
                new_sparse_method = "file sparse_file=GAP3.xml.sparseX.GAP_2026_5_15_180_15_16_47_5151.fixed "
            else:
                new_sparse_method="file sparse_file=GAP3.xml.sparseX.GAP_2026_5_15_180_15_16_47_5152.fixed"
            #+ descriptor_list[i][4]  # whatever you want
        else:
            new_sparse_method = sparse_method
        s = re.sub(r'sparse_method=[^\s]+', f'sparse_method={new_sparse_method}', s)
        s = re.sub(r'zeta=[^\s]+', 'zeta=2', s)
        s = s.replace("{", "{{").replace("}", "}}")

        gap_string = gap_string + s + " : "
    gap_string = gap_string[:-3] + "} e0=0"

    #train the model
    print(gap_string)
    trained = subprocess.run(gap_string, shell=True, capture_output=True, text=True)
    for line in trained.stdout.splitlines():
        print(line)
    print("Trained, saved potential to " + gap_name)



def train_model_from_object(gap_name: str, train_file: str, energy_key, hyperparams: SoapTurboParams, n_sparse):
    gp='gap_fit'
    if hyperparams.bonding_hard is not None:
        gp ='gap_fit_old'
    gap_string= gp+" energy_parameter_name="+ energy_key+" force_parameter_name=f virial_parameter_name=vio do_copy_at_file=F sparse_separate_file=T gp_file=" + gap_name +" at_file="+ train_file +" default_sigma={"+ " ".join(map(str, hyperparams.default_sigma)) +"} gap={"
    element_energy_string = "e0=0"

    #create the gap-string
    for i in range(0, len(hyperparams.add_species)):
    # Format arrays for GAP string
        alpha_max_str = "{{" + " ".join(map(str, hyperparams.alpha_max)) + "}}"
        atom_sigma_r_str = "{{" + " ".join(map(str, hyperparams.atom_sigma_r)) + "}}"
        atom_sigma_t_str = "{{" + " ".join(map(str, hyperparams.atom_sigma_t)) + "}}"
        central_weight_str = "{{" + " ".join(map(str, hyperparams.central_weight)) + "}}"
        species_Z_str = "{{" + " ".join(map(str, hyperparams.species_Z)) + "}}"
        default_sigma_str = "{{" + " ".join(map(str, hyperparams.default_sigma)) + "}}"
    
        central_index = hyperparams.add_species[i]
        n_species = len(hyperparams.species_Z)
    
        # Handle bonding parameters
        bonding_soft_str = ""
        bonding_hard_str = ""
        if hyperparams.bonding_hard is not None:
            bonding_soft_str = "bonding_soft={{" + " ".join(map(str, hyperparams.bonding_soft)) + "}} "
            bonding_hard_str = "bonding_hard={{" + " ".join(map(str, hyperparams.bonding_hard)) + "}}"
    
        # Build the GAP string with concatenation
        s = "soap_turbo " + \
            f"sparse_method={hyperparams.sparse_method} " + \
            f"n_sparse={n_sparse} " + \
            "l_max=" + str(hyperparams.l_max) + " " + \
            "alpha_max=" + alpha_max_str + " " + \
            "atom_sigma_r=" + atom_sigma_r_str + " " + \
            "atom_sigma_t=" + atom_sigma_t_str + " " + \
            "rcut_hard=" + str(hyperparams.rcut_hard) + " " + \
            "rcut_soft=" + str(hyperparams.rcut_soft) + " " + \
            "central_weight=" + central_weight_str + " " + \
            "zeta=" + str(hyperparams.zeta) + " " + \
            "delta=" + str(hyperparams.delta) + " " + \
            "covariance_type=dot_product " + \
            "n_species=" + str(n_species) + " " + \
            "species_Z=" + species_Z_str + " " + \
            "central_index=" + str(central_index) + " " + \
            "add_species=F " + \
            "basis=" + hyperparams.basis + " " + \
            "compress_mode=\"trivial\" : " + \
            "soap_turbo " + \
            "sparse_method=" + str(hyperparams.sparse_method)  + " " + \
            f"n_sparse={n_sparse} " + \
            "l_max=" + str(hyperparams.l_max) + " " + \
            "alpha_max=" + alpha_max_str + " " + \
            "atom_sigma_r=" + atom_sigma_r_str + " " + \
            "atom_sigma_t=" + atom_sigma_t_str + " " + \
            "rcut_hard=" + str(hyperparams.rcut_hard) + " " + \
            "rcut_soft=" + str(hyperparams.rcut_soft) + " " + \
            "central_weight=" + central_weight_str + " " + \
            "zeta=" + str(hyperparams.zeta) + " " + \
            "delta=" + str(hyperparams.delta) + " " + \
            "covariance_type=dot_product " + \
            "n_species=" + str(n_species) + " " + \
            "species_Z=" + species_Z_str + " " + \
            "central_index=" + str(2) + " " + \
            "add_species=F " + \
            "basis=" + hyperparams.basis + " " + \
            "compress_mode=\"trivial\""
    
        # Add bonding parameters if they exist
        if hyperparams.bonding_hard is not None:
            s = s + " " + bonding_soft_str + bonding_hard_str

        gap_string = gap_string + s + " : "
    #gap_string = gap_string + " distance_Nb order=2 compact_clusters=T cutoff=5.0 n_sparse=10 covariance_type=ard_se delta=0.5 theta_uniform=1.0 sparse_method=uniform Z1=6 Z2=6 add_species=F : "
    
    #gap_string = gap_string + " distance_Nb order=2 compact_clusters=T cutoff=5.0 n_sparse=10 covariance_type=ard_se delta=0.5 theta_uniform=1.0 sparse_method=uniform Z1=6 Z2=8 add_species=F : "
    #gap_string = gap_string + " distance_Nb order=2 compact_clusters=T cutoff=5.0 n_sparse=10 covariance_type=ard_se delta=0.5 theta_uniform=1.0 sparse_method=uniform Z1=6 Z2=1 add_species=F : "
    
    gap_string = gap_string[:-3] + "} e0=0"

    #train the model
    print(gap_string)
    trained = subprocess.run(gap_string, shell=True, capture_output=True, text=True)
    for line in trained.stdout.splitlines():
        print(line)
    print("Trained, saved potential to " + gap_name)



def bootstrap(amount: int, percentage : float, file: str, folder):
    structures = read(file, ":")
    # Split
    for i in range(0,amount):
        x = int(len(structures)*percentage)
        selected = random.sample(structures, x)
        write("./"+ folder + "/train_subset_" + str(i) + ".xyz",selected)

def trainfile_by_weight(num: int,file_name):
    file = "./train_by_weight.xyz"
    atoms = read(file, index = ':')
    if (num*100<len(atoms)):
        x=num*100
    else:
        x=len(atoms)
    write(file_name, atoms[:x])

    return x

def what_size(num: int,file_name):
    file = "./train_by_weight.xyz"
    atoms = read(file, index = ':')
    write(file_name, atoms[int(float(num/3)*len(atoms)):int(float((num+1)/3)*len(atoms))])



def train_ensemble(amount: int, boot_percentage: float, savefolder, energy_key, full_train, bootstrap_, folder,test, sparse_method):
    if not os.path.exists(savefolder):
        os.makedirs(savefolder)
    # split the train into smaller subsets and keep the sparse same
    lista = []
    if (bootstrap_):
        bootstrap(amount, boot_percentage, "train.xyz", folder)
    else:
        partition(10,boot_percentage,full_train, folder)
    if sparse_method=="different":
        methods = ["file", "cur_covariance", "cur_points", "random", "pivot", "cluster", "kmeans", "covariance", "fuzzy"] 
        for i in range(0,len(methods)):
            #take random elements from train.xyz
            gap_name= "GAP" + str(i) + ".xml"
            train_model(gap_name, "./"+ folder +f"/train_subset_{i}.xyz", energy_key, methods[i])
            # fit the models to test data
            command = "quip E=T F=T atoms_filename=" + test +" param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +"/quip_" + str(i) + ".xyz"
            print(command)
            result = subprocess.run(command, shell=True, capture_output=True, text=True)
    else:       
        for i in range(0,amount):
            #take random elements from train.xyz
            gap_name= "GAP" + str(i) + ".xml"
            train_model(gap_name, "./"+ folder +f"/train_subset_{i}.xyz", energy_key, sparse_method)
            # fit the models to test data
            command = "quip E=T F=T atoms_filename=" + test +" param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +"/quip_" + str(i) + ".xyz"
            print(command)
            result = subprocess.run(command, shell=True, capture_output=True, text=True)

        
    
def train_ensemble_from_object_compare(amount: int, boot_percentage: float, test_percentage: float, savefolder, energy_key, train_file, gap_prefix, quip_prefix, hyperparams_r: SoapTurboParams, hyperparams_c: SoapTurboParams):
    #PLOTTAA KAKS SAMASTA DATASTA VASTAKKAIN, TAI VERTAA JOPA KOMITEOITA
    # split the train into smaller subsets and keep the sparse same
    lista = []
    maesr = []
    stdsr=[]
    maesc = []
    stdsc=[]
    structures = read(train_file, ":")
    for i in range(0,amount):
        """x = int(len(structures)*boot_percentage)
        y = int(len(structures)*test_percentage)
        print("selecting the train set...")
        selected = random.sample(structures, x)
        print("selected")
        print(len(selected))
        test_set = [s for s in structures if s not in selected]
        print("selecting the test set...")
        test_set = random.sample(test_set, y)
        print("selected")
        write('train_set.xyz', selected)
        write('test_set.xyz', test_set)
        #take random elements from train.xyz
        gap_name_r= gap_prefix + str(i) + "_r.xml"
        gap_name_c= gap_prefix + str(i) + "_c.xml"
        #train_model_from_object(gap_name_r, 'train_set.xyz', energy_key, hyperparams_r)
        #command = "quip E=T F=T atoms_filename=test_set.xyz param_filename=" + gap_name_r +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + "_r.xyz"
        #print(command)
        #result = subprocess.run(command, shell=True, capture_output=True, text=True)"""
        mae_,std_ = analyzeOne(savefolder +quip_prefix + str(i) + "_r.xyz",savefolder +quip_prefix + str(i) + "_r.xyz", energy_key)
        maesr.append(mae_)
        stdsr.append(std_)
        
        #train_model_from_object(gap_name_c, 'train_set.xyz', energy_key, hyperparams_c)
        # fit the models to test data
        #command = "quip E=T F=T atoms_filename=test_set.xyz param_filename=" + gap_name_c +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + "_c.xyz"
        #result = subprocess.run(command, shell=True, capture_output=True, text=True)
        mae_,std_ = analyzeOne(savefolder +quip_prefix + str(i) + "_c.xyz", savefolder +quip_prefix + str(i) + "_c.xyz", energy_key)
        maesc.append(mae_)
        stdsc.append(std_)
    #subprocess.run("rm test_set.xyz", shell=True, capture_output=True, text=True)
    #subprocess.run("rm -r"+savefolder, shell=True, capture_output=True, text=True)
    avgmaer = np.mean(maesr)
    avgmaec = np.mean(maesc)
    avgstdr = np.mean(stdsr)
    avgstdc = np.mean(stdsc)

    fig, ax1 = plt.subplots()

        
    plt.figure()
    plt.plot(maesr, '-o', label=f"MAE (regular), mean={avgmaer:.3f}kcal/mol", color='blue')
    plt.plot(maesc, '-o', label=f"MAE (connectivity), mean={avgmaec:.3f}kcal/mol", color='red')
    plt.xlabel('Model number', fontsize=16)
    plt.ylabel('MAE (kcal/mol)', fontsize=16)
    plt.legend(loc='upper left')
    plt.savefig('connect_test2')
    plt.show()

def train_bootstrap_model(energy_key, train, test, bootstrap, custom, folder):
    mae = {}
    std = {}
    for i in range(10, 110, 10):
        train_ensemble(10, float(i)/100, custom+ str(i), energy_key, train, bootstrap, folder, test)
        mae_,std_ = analyze(custom + str(i), test,energy_key)
        mae[i] = mae_
        std[i] = std_
        print("MAE:"+ str(mae))

    with open("mae.pkl", "wb") as f:
        pickle.dump(mae, f)
    with open("std.pkl", "wb") as f:
        pickle.dump(std, f)
    labels = list(mae.keys()) 
    values = list(mae.values()) 
    labels1 = list(std.keys()) 
    values1 = list(std.values())
    values2 = []
    for i in values1:
        values2.append(np.mean(i))


    #Make a plot with the real value, std as error and the predicted value

    plt.figure()
    
    plt.plot(labels, values, '-o', label = "MAE")
    #plt.plot(labels1, values2, '-o', label = "mSTD")
    plt.ylabel('MAE(kcal/mol)')
    plt.xlabel('Percentage in a bootstrap')
    plt.title('Mean absolute error')
    plt.legend()
    plt.savefig(custom)
    return(mae, std)

    

def train_by_weight():
    amounts = []
    stds = []
    
    for i in range(1, 7):
        variance_sum = 0
        amounts.append(trainfile_by_weight(i,"tw.xyz"))
        train_model("GAP.xml","tw.xyz",elements, elements_by_num)
        command = "quip E=T F=T atoms_filename=test_by_weight.xyz param_filename=GAP.xml | grep AT | sed 's/AT//' > ./by_weight/quip"+str(i)+".xyz"
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        ref_energy_key = "energy_exp"     # change if needed
        gap_energy_key = "energy"         # GAP energy key
        ref_atoms = read("test_by_weight.xyz", ":")
        ref_energies = np.array([a.info[ref_energy_key] for a in ref_atoms])
        gap_energies=[]
        gap_atoms = read("./by_weight/quip"+str(i)+".xyz", ":")
        gap_energies =(np.array([a.get_total_energy() for a in gap_atoms]))
        print(len(gap_atoms))
        print(len(gap_energies))
        print(len(ref_energies))
        for a in range (0,len(ref_energies)):
            variance_sum += (gap_energies[a]-ref_energies[a])**2
        stds.append(math.sqrt(float(variance_sum)/len(ref_energies)))  

    #print("plot: " + str(len(plot)))
    #print("amounts: " + str(len(amounts)))
    
    labels = amounts
    values = stds
    plt.plot(labels, values, '-o')
    plt.ylabel('Average error (kcal/mol)')
    plt.xlabel('Training set comprised of n smallest molecules by weight')
    plt.title('')
    plt.savefig('by_weight_learning_curve')
    plt.show()

def compare_sizes():
    amounts = []
    stds = []
    plt.figure(figsize=(6, 6))
    plt.xlabel("Reference energy")
    plt.ylabel("GAP energy")
    plt.title(f"Energy comparison")
    plt.grid(True)
    plt.tight_layout()

    for i in range(0, 3):
        variance_sum = 0
        what_size(i,"tw.xyz")
        train_model("GAP.xml","tw.xyz",elements, elements_by_num)
        command = "quip E=T F=T atoms_filename=test_by_weight.xyz param_filename=GAP.xml | grep AT | sed 's/AT//' > ./by_weight/quip"+str(i)+".xyz"
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        
        ref_energy_key = "energy_exp"     # change if needed
        gap_energy_key = "energy"         # GAP energy key
        ref_atoms = read("test_by_weight.xyz", ":")
        E_ref = np.array([a.info[ref_energy_key] for a in ref_atoms])
        gap_energies=[]
        gap_atoms = read("./by_weight/quip"+str(i)+".xyz", ":")
        E_gap =(np.array([a.get_total_energy() for a in gap_atoms]))
        for a in range (0,len(E_ref)):
            variance_sum += (E_gap[a]-E_ref[a])**2
        stds.append(math.sqrt(float(variance_sum)/len(E_ref))) 
        rmse = np.sqrt(np.mean((E_gap - E_ref) ** 2))

        # Plot
        if (i==0):
            label_ = 'Small'
        elif (i==1):
            label_ = 'Medium'
        else:
            label_ = 'Large'
        plt.scatter(E_ref, E_gap, s=20, alpha=0.7, label=label_)
        
        plt.plot([E_ref.min(), E_ref.max()],
                [E_ref.min(), E_ref.max()],
                "k--", lw=1) 

    #print("plot: " + str(len(plot)))
    #print("amounts: " + str(len(amounts)))
    
    plt.legend()
    plt.savefig('compare_size1')
    plt.show()

def change_sparse_compare(energy_key, train, test, bootstrap, custom, folder):
    mae_results = {}  # Store results for both methods
    std_results = {}
    sparse_methods = ["different","file", "cur_covariance", "cur_points", "random", "pivot", "cluster", "kmeans", "covariance", "fuzzy"]
    
    for method in sparse_methods:
        mae = {}
        std = {}
        
        """for i in range(10, 110, 10):
            train_ensemble(11, float(i)/100, custom + str(i), energy_key, train, bootstrap, folder, test, method)
            mae_, std_ = analyze(custom + str(i), test, energy_key)
            mae[i] = mae_
            std[i] = std_
            print(f"Method: {method}, i={i}, MAE: {mae_}, Var: {std_}")"""

        mae_results[method] = mae
        std_results[method] = std
        
        # Save results for each method
        with open(f"mae_{method}.pkl", "rb") as f:
            mae_results = pickle.load(f)
        with open(f"std_{method}.pkl", "rb") as f:
            std_results = pickle.load(f)
        with open(f"mae_{method}.pkl", "wb") as f:
            pickle.dump(mae_results, f)
        with open(f"std_{method}.pkl", "wb") as f:
            pickle.dump(std_results, f)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(sparse_methods)))

    # Subplot 1: MAE
    for idx, method in enumerate(sparse_methods):
        labels = list(mae_results[method].keys())
        values = list(mae_results[method].values())
        ax1.plot(labels, values, '-', label=f"{method}", color=colors[idx], linewidth=1.5, marker='o', markersize=4)

    ax1.set_xlabel('Percentage in bootstrap (%)', fontsize = 16)
    ax1.set_ylabel('MAE (kcal/mol)', fontsize = 16)
    ax1.set_title('Mean Absolute Error', fontsize = 16)
    ax1.legend(loc='best', fontsize='large', ncol=2)
    #ax1.grid(True, alpha=0.3)

    # Subplot 2: Mean variance (STD)
    for idx, method in enumerate(sparse_methods):
        labels = list(std_results[method].keys())
        std_vals = list(std_results[method].values())
        std_means = [np.mean(v) if isinstance(v, list) else v for v in std_vals]
        ax2.plot(labels, std_means, '-', label=f"{method}", color=colors[idx], linewidth=1.5, marker='s', markersize=4)

    ax2.set_xlabel('Percentage in bootstrap (%)', fontsize = 16)
    ax2.set_ylabel('Mean variance (kcal/mol)', fontsize = 16)
    ax2.set_title('Mean Variance', fontsize = 16)
    ax2.legend(loc='best', fontsize='large', ncol=2)
    #ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("sparse_compare_full", dpi=300)
    plt.show()
    
    return mae_results, std_results

def compare_amount():
    amounts = []
    vars = []
    modified_vars = []
    modified_maes = []
    maes = []
    modified_means = []
    #train_ensemble_from_object(100,"bigfolder", "e_diff", "train.xyz","test.xyz","/", "validate1.xyz")
    
    for i in range(1, 11, 1):
        """tempvar = []
        tempmodvar = []
        tempmae = []
        tempmodmae =[]"""
        amounts.append(i)
        #for a in range(0,10):
        (mae,modified_mae, stds_real, means, modified_means, gap_energies, errors, vstds, inside, ranges) = analyze_committee("bigfolder", "test.xyz", "e_diff", "okay",10,i, 0)
        """    tempvar.append(np.mean(stds_real))
            tempmodvar.append(np.mean(vstds))
            tempmae.append(mae)
            tempmodmae.append(modified_mae)
        vars.append(np.mean(tempvar))
        modified_vars.append(np.mean(tempmodvar))
        maes.append(np.mean(tempmae))
        modified_maes.append(np.mean(tempmodmae))"""
        vars.append(np.mean(stds_real))
        modified_vars.append(np.mean(vstds))
        maes.append(mae)
        modified_maes.append(modified_mae)

    plt.figure()
    plt.plot(amounts, maes, '-o', label="MAE", color='blue')
    plt.plot(amounts, modified_maes, '-o', label="Modified MAE", color='yellow')
    plt.plot(amounts, vars, '-o', label="Variance", color='red')
    #plt.plot(amounts, modified_vars, '-o', label="Modified variance", color='green')
    plt.xlabel('Amount of models in the committee', fontsize=16)
    plt.ylabel('kcal/mol' , fontsize=16)
    plt.legend(loc='lower left' , fontsize=16, bbox_to_anchor=(0.0, 0.05))
    plt.savefig('amount_test_10')
    plt.show()

def train_ensemble_from_object(amount: int, savefolder, energy_key, train_file, test_file, quip_prefix, validate_file, n_sparse, valid2):
    #mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside = analyze_committee(savefolder, test_file, "e_diff", "diff", 10, 10, 0)
    if not os.path.exists(savefolder):
        os.makedirs(savefolder)
    if not os.path.exists("compare"):
        os.makedirs("compare")
    # split the train into smaller subsets and keep the sparse same
    lista = []
    maes = []
    stds=[]
    sparse_methods = [ "cur_covariance", "cur_points", "random", "pivot", "cluster", "kmeans", "covariance", "fuzzy"]
    zetas = [4,3,2,1]
    rcutd = [3,4,5,6]
    rmargins = [0.5,1,1.5,2]
    combinations = []
    for zeta in zetas:
        for rcut in rcutd:
            for rmargin in rmargins:
                for atom_sigma in rmargins:
                    combinations.append([zeta,rcut, rmargin,atom_sigma]) 

    gap_params = SoapTurboParams(
        sparse_method = "random",
        sparse_files=["train_sparse"],
        default_sigma=[0.008, 0.04, 0, 0],
        species_n=10,
        l_max=4,
        n_max=6,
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
        add_species=[1],
        basis="poly3",
        radial_enhancement=1,
        atom_sigma_r_scaling=[1.0],
        atom_sigma_t_scaling=[1.0],
        bonding_hard=None,  # Actual values
        bonding_soft=None  # Actual values
        )
    gap_name = "GAP.diffparam.xml"
    for i in range(0,amount):
        combination = random.choice(combinations)
        combinations.remove(combination)
        gap_params.zeta=combination[0]
        gap_params.rcut_soft = combination[1]
        gap_params.rcut_hard=gap_params.rcut_soft+combination[2]
        gap_params.atom_sigma_r=[combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3]]
        gap_params.atom_sigma_t=[combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3], combination[3]]
        #gap_params.sparse_method=sparse_methods[i%8]
        train_model_from_object(gap_name, train_file, energy_key, gap_params, n_sparse)
        command = "quip E=T F=T atoms_filename="+test_file+" param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + ".xyz"
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        command = "quip E=T F=T atoms_filename="+validate_file+ " param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + "validate.xyz"
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        command = "quip E=T F=T atoms_filename="+valid2+ " param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ "compare" +quip_prefix + str(i) + ".xyz"
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        command = "quip E=T F=T atoms_filename="+"testactivevalid.xyz"+ " param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./"+ "compare" +quip_prefix + str(i) + "validate.xyz"
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
    mae, mae2, stds_real, means, modified_means, gap_energies, errors, vstds, inside, ranges = analyze_committee(savefolder, test_file, "e_diff", "diff", 10, 10, 0)
    return mae
    #analyze_committee_nomod(savefolder, test_file, "e_diff", "newbest2")
#ek = "energy_exp"
#change_sparse_compare("e_diff","train.xyz", "test.xyz", True, "sparse_compare","subsets")
#train_ensemble(11, 1, "sparse100", "e_diff", "train.xyz", True, "sparse_compare1", "test.xyz", "different")
#analyze_committee_nomod("sparse100", "test.xyz", "e_diff", "sparse")
#compare_sizes()
#what_size(0, '0.xyz')
#what_size(1, '1.xyz')
#train_by_weight()
#compare_amount()
#train_ensemble(10, 0.4, "GAP40abs","energy_exp", "train_old.xyz", True, "savefol", "test_old.xyz", "random")
#analyze_committee_nomod("bigfolder", "test.xyz", "e_diff", "newbest2")
#train_ensemble_from_object(10,"tempfolderhypernosparse/", "e_diff", "train.xyz", "test.xyz","", "validate1.xyz",100)
#analyze_committee("tempfolderhypernosparse/", "test.xyz", "e_diff", "hyperminus1", 10, 10, 1)

#train_ensemble_from_object_compare(50, 0.9,0.1, "bondfolder/", "energy_exp", "../data/dataset_bin2.xyz", "gap_con", "quip_con", gap_params, old_gap_params)
#train_ensemble_from_object_compare(10, 0.9,0.1, "bondfolder2/", "energy2", "bondfolder2/quip_con0_c.xyz", "gap_con", "quip_con", gap_params, old_gap_params)

"""plt.figure()
values = [10,20,30,40,50,60,70,80,90,100]
mae_partition_energy = {10: 1.9671688888844747, 20: 1.8078727298423274, 30: 1.7576073705650441, 40: 1.7287008706508973, 50: 1.7098831413829039, 60: 1.6959967350395433, 70: 1.6810816637617791, 80: 1.6702777778476996, 90: 1.6612741765472738, 100: 1.6558097242710066}
mae_partition_ediff = {10: 0.9740865351363492, 20: 0.9281902608540245, 30: 0.9078854717250638, 40: 0.8873705397872658, 50: 0.8731705116501493, 60: 0.8638747085005264, 70: 0.8594948977072461, 80: 0.8491107198634362, 90: 0.8437176446319598, 100: 0.837926375564557}
bootstrap_energy= {10: 1.9936751222472895, 20: 1.7926582726395597, 30: 1.7456692308056203, 40: 1.725141334346151, 50: 1.7124890526438543, 60: 1.7027500758708976, 70: 1.6886257961625806, 80: 1.677467362095105, 90: 1.6624593438330943, 100: 1.6558097242825975}
bootstrap_ediff={10: 0.9808214274352374, 20: 0.9535525908080622, 30: 0.8994479219389235, 40: 0.8961763528189376, 50: 0.8685070828179856, 60: 0.8695480381281796, 70: 0.850671031439493, 80: 0.849854088239308, 90: 0.8445333044916331, 100: 0.8379263755568565}

plt.plot(values, mae_partition_ediff.values(),'-o', label="learning delta function, balanced subsets")
plt.plot(values, mae_partition_energy.values(),'-o', label="learning absolute function, balanced subsets")
plt.plot(values, bootstrap_ediff.values(), '-o', label="learning delta function, random subsets")
plt.plot(values, bootstrap_energy.values(),'-o', label="learning absolute function, random subsets")
plt.ylabel('MAE(kcal/mol)')
plt.xlabel('Percentage in a bootstrap')
plt.title('Mean absolute error')
plt.legend(loc='upper right', fontsize='small')
plt.savefig("compare_real")
plt.show()"""

# Tee etta kaikki runaa omassa folderissa, ett4ei sotke pääfolderia. 
#valitse pienia, keskisuuria sekä isoja ja plottaa mae suhteessa setin kokoon
#analyze_committee("diffparam.save", "test.xyz", "e_diff", "changing hyperparameters, modified stds")
#train_ensemble(10, 1, "different_sparse", "e_diff", "train.xyz", True, "savefolder", "test.xyz", "different")
#analyze_committee_nomod("different_sparse", "test.xyz","e_diff", "different_test")
"""maes = []
lista = range(10,110,10)
for i in lista:
    mae, stds_real, means, gap_energies, errors = analyze_committee_nomod(f"savefolder{i}", "test.xyz", "e_diff", "comparesparsebig" )
    maes.append(mae)
    #maes.append(train_ensemble_from_object(10,f"savefolder{i}", "e_diff", "train.xyz","test.xyz","/", "validate1.xyz", i))
plt.figure()
print(maes)
plt.plot(lista, maes,'-o')
plt.ylabel('MAE(kcal/mol)', fontsize = 16)
plt.xlabel('Amount of sparse points', fontsize = 16)
#plt.title('Mean absolute error')
#plt.legend(loc='upper right', fontsize='small')
plt.savefig("compare_sparse_points_big")
plt.show()"""
#train_ensemble(amount: int, boot_percentage: float, savefolder, energy_key, full_train, bootstrap_, folder,test)
#train_ensemble(10, boot_percentage: float, savefolder, energy_key, full_train, bootstrap_, folder,test)
#analyze_committee("diffparam.save", "test.xyz", "e_diff", "final")
#analyze_committee("diffparam.save", "test.xyz", "e_diff", "changing hyperparameters_duplicate")
#bootstrap(10, 0.7, "../mace/train.xyz", "MACEsubset")
train_ensemble_from_object(10, 'big_real', 'energy2', 'train_big.xyz', 'test_big.xyz', '', 'train.xyz', 1000, 'test.xyz')