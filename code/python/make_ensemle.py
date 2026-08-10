import subprocess
import re
import random
import periodictable
from ase import Atoms
from ase.calculators.emt import EMT
from gpaw import GPAW,FermiDirac
from ase.io import read, write

train_file="../data/train.xyz"
treshold_descriptors = 100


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


#capture the amount of descriptors of each descriptors by running an easy training command

# capture the output of the command
def get_descriptors(file):
    descriptors = []
    for el in elements_by_num:
        print(el)
        #print("i")
        string = ""
        string2 = ""
        for i in elements_by_num:
            string = string + " " + str(i)
        for i in elements:
            string2 = string2 + " " + str(i) + ":0"
        string = string[1:] 
        command = "gap_fit energy_parameter_name=energy_exp do_copy_at_file=F sparse_separate_file=T gp_file=GAPa.xml at_file=" + file +" default_sigma={0.008 0.04 0 0} gap={soap sparse_method=index_file sparse_file=sparse_indices_every_10.txt l_max=4 n_max=8 atom_sigma=0.5 cutoff=7.0 radial_scaling=-0.5 cutoff_transition_width=1.0 central_weight=1.0 delta=0.2 covariance_type=ard_se theta_uniform=1.0  species_Z={{" + string + "}} Z=" + str(el) + " n_species=10 add_species=F} e0={" + string2 + "} sparsify_only_no_fit=T"
        #print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        #print("h")
        lines=iter(result.stdout.splitlines())
        for line in lines:
            #print("x")
            #print(line)
            if line.startswith("Number of descriptors:"):
                print(line)
                match = re.search(r"Number of descriptors:\s*(\d+)", line)
                if match:
                    number = int(match.group(1))
                    descriptors.append(number)


                break


    #make new lists for only the descriptors which exceed the treshold amount
    exceeding_elements= []
    exceeding_descriptors=[]
    exceeding_by_num=[]
    for i in range(0,len(elements)):
        if descriptors[i]>treshold_descriptors:
            exceeding_elements.append(elements[i])
            exceeding_descriptors.append(descriptors[i])
            exceeding_by_num.append(elements_by_num[i])
    return [exceeding_elements, exceeding_descriptors, exceeding_by_num]




def train_model(elements_bynum: list[int], elements: list[str], descriptors: list[int], start: int, interval: int, gap_name: str, train_file: int, total: list[str], total_by_num: list[int]):
    #create the sparse files
    for a in elements:
        print(str(a))
    for i in range(0,len(elements)):
        structures = read(train_file, index=':')
        #print("./sparse_files/"+ str(elements[i]) +".txt")
        make_sparse_files(start, interval, elements[i], descriptors[i])
    print("Sparse files created.")
    gap_string= "gap_fit energy_parameter_name=energy_exp do_copy_at_file=F sparse_separate_file=T gp_file=" + gap_name +" at_file="+ train_file +" default_sigma={0.008 0.04 0 0} gap={"
    element_energy_string = ""
    for i in total_by_num:
        element_energy_string = element_energy_string + str(i) + ":0:"
    element_energy_string = element_energy_string[:-1]

    #create the gap-string
    for el in range(0,len(elements)):
        sparse_filename = "./sparse_files/"+ str(elements[el]) +".txt"
        elements_string=""
        for i in total_by_num:
            elements_string = elements_string + " " + str(i)
        elements_string = elements_string[1:]
        n_species= len(total)
        string = "soap l_max=4 n_max=8 atom_sigma=0.5 cutoff=7.0 radial_scaling=-0.5 cutoff_transition_width=1.0 central_weight=1.0 sparse_method=index_file sparse_file=" + sparse_filename + " delta=0.2 covariance_type=ard_se theta_uniform=1.0  species_Z={{" + elements_string + "}} Z=" + str(elements_bynum[el]) +" n_species=" + str(n_species) + " add_species=F"
        gap_string = gap_string + string + " : "
    gap_string = gap_string[:-3] + "} e0={" + element_energy_string + "}"

    #train the model
    print(gap_string)
    trained = subprocess.run(gap_string, shell=True, capture_output=True, text=True)
    for line in trained.stdout.splitlines():
        print(line)
    print("Trained, saved potential to " + gap_name)

def make_sparse_files(start, interval, el, total):
    filename = "./sparse_files/"+ str(el) +".txt"
    # Open the file in write mode
    with open(filename, "w") as f:
        for i in range(start, total, interval):  # start at 10, step by 10, up to 321
            f.write(f"{i}\n")

def make_train_split(amount: int):
    # Read all structures
    structures = read("train.xyz", ":")
    num_to_pick = int(len(structures) * 0.8)
    for i in range(0,amount):
        # Determine number of elements to pick (80%)
        num_to_pick = int(len(structures) * 0.8)
        # Randomly pick 80% without replacement
        picked_indices = random.sample(range(len(structures)), num_to_pick)
        picked = [structures[i] for i in picked_indices]
        write("./train_files/train" + str(i) + ".xyz", picked)

def train_ensemble(amount: int, total, total_by_num):

    # split the train into smaller subsets and keep the sparse same
    make_train_split(amount)
    lista = []
    for i in range(0,amount):
        #take random elements from train.xyz
        gap_name= "GAP_real" + str(i) + ".xml"
        lista = get_descriptors("./train_files/train" + str(i) + ".xyz")
        train_model(lista[2], lista[0], lista[1], 1, amount, gap_name, "./train_files/train" + str(i) + ".xyz", total, total_by_num)
        # fit the models to test data
        command = "quip E=T F=T atoms_filename=test.xyz param_filename=" + gap_name +" | grep AT | sed 's/AT//' > ./quip_tests_real/quip_test" + str(i) + ".xyz"
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
    

    
train_ensemble(5, elements, elements_by_num)

