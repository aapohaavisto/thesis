from make_ensemble import train_ensemble_from_object
import random
from ase.io import read, write
from analyze import analyze_committee
import matplotlib.pyplot as plt
import subprocess

def active():
    database = "train.xyz"
    test="test.xyz"
    validate ="alpha_set.xyz"
    train_file ="active_train.xyz"
    structure_file="active_test.xyz"
    random_file="random.xyz"
    structures=read(database, ":")
    random.shuffle(structures)
    train_set=structures[:100]
    validate2=structures[100:150]
    validate3=structures[150:175]
    structures = [s for s in structures if s not in train_set and s not in validate2 and s not in validate3]
    structures_full = structures
    maes=[]
    mae2s=[]
    maesrandom=[]
    amounts=[]
    n=0
    threshold = 0.2
    lim_percentage=0.2
    write("testactive.xyz",validate2)
    write("testactivevalid.xyz",validate3)
    done = False
    while (not done):
        n +=1
        #random.shuffle(train_set)
        pituus= len(train_set)
        random.shuffle(structures_full)
        write(random_file, structures_full[:pituus])
        #write(validate,train_set[0:len(train_set)//10])
        write(train_file, train_set)
        write(structure_file, structures)
        print(len(structures))
        
        #maesrandom.append(train_ensemble_from_object(10,"diffparam.random", "e_diff", random_file, "testactive.xyz","/", "alpha_set.xyz", len(train_set)//10, "testactive.xyz"))
        train_ensemble_from_object(10,"diffparam.save"+ str(n), "e_diff", train_file, structure_file,"/", "alpha_set.xyz", len(train_set)//10, "testactive.xyz")
        """command = "quip E=T F=T atoms_filename="+validate+ " param_filename=GAP.diffparam.xml | grep AT | sed 's/AT//' > ./"+ savefolder +quip_prefix + str(i) + "validate.xyz"
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)"""
        mae,x,stds_real, means, y,gap_energies, errors, vstds, c, ranges = analyze_committee("diffparam.save"+str(n), structure_file, "e_diff", f"Active learning,{len(train_set)} structures", 10, 10, 0)
        #mae2, x,stds_real, means, y,gap_energies, errors, vstds2, c = analyze_committee("compare", "testactive.xyz", "e_diff", f"Active learning,{len(train_set)} structures2",10, 10, 0)
        #mae3, x,stds_real, means, y,gap_energies, errors, vstds3, c = analyze_committee("diffparam.random", "testactive.xyz", "e_diff", f"Active learning,{len(train_set)} structures3", 10, 10, 0)
        max_error_estimate = max(vstds)
        added_set=[]
        maes.append(mae)
        #mae2s.append(mae2)
        #maesrandom.append(mae3)
        amounts.append(len(train_set))
    
        # Create sorted list of (structure, vstd) pairs
        struct_vstd_pairs = list(zip(structures, vstds))
    
        # Sort by vstd descending
        struct_vstd_pairs.sort(key=lambda x: x[1], reverse=True)
    
        # Select top n largest vstds
        added_set = [struct for struct, vstd in zip(structures, vstds) if vstd > threshold]
        if (len(added_set)>(lim_percentage)*len(train_set)):
            added_set = [struct for struct, vstd in struct_vstd_pairs[:int((lim_percentage)*len(train_set))]]
        """for i in(range(0, len(vstds))):
            if (vstds[i]>2):
                added_set.append(structures[i])"""
        print(f"added length: {len(added_set)}")
        if (len(added_set) == 0):
            done = True
        else:
            structures = [s for s in structures if s not in added_set]
            train_set += added_set
        print(vstds)
        print(added_set)
        
    plt.figure()
    plt.plot(amounts,mae2s, marker='o', label='reference set')
    plt.plot(amounts,maesrandom, marker='o', label='random training set')
    print(amounts)
    print(maes)
    print(mae2s)
    print(maesrandom)
    plt.title("Amount of training points vs MAE")
    plt.ylabel("MAE (kcal/mol)", fontsize=16)
    plt.xlabel("Amount of training points",fontsize=16)
    plt.plot(amounts,maes, marker='o', label='structure pool')
    plt.ylabel("MAE (kcal/mol)", fontsize=16)
    plt.xlabel("Number of training points",fontsize=16)
    plt.legend(loc='upper right', framealpha=0.4, fontsize=16)
    plt.savefig("activenone")
    plt.show()
    



#analyze_committee("diffparam.save", structure_file, "e_diff", f"Active learning,{len(train_set)} structures")
active()
#train_ensemble_from_object(10,"diffparam.save/", "e_diff", "train.xyz", "test.xyz","/", "alpha_set.xyz", 10)
#mae2, x,stds_real, means, y,gap_energies, errors, vstds2, c = analyze_committee("diffparam.save/", "test.xyz", "e_diff", f"Active learning,structures2", 10, 10 , 0)
#print(len(structures))