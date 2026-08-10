from make_ensemble import train_model
from make_ensemble import train_model_from_object
from analyze import analyzeOne
from ase.io import read, write
import random
import os
from datetime import datetime
import matplotlib.pyplot as plt
import subprocess

def cross_validate(file, k: int, energy_key, savefig, save_figs, hyper_params):
    dataset = read(file, ":")
    random.shuffle(dataset)
    train = []
    test = []
    maes = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = "../data/cross_validate" + timestamp
    os.mkdir( folder_name, 0o755 )
    print ("Path is created")
    train_len = len(dataset)//k
    for i in range(0,k):
        if (i == k-1):
            test = dataset[i*train_len:]
            train = dataset[0:i*train_len]
        else:
            test = dataset[i*train_len:(i+1)*train_len]
            train = dataset[:i*train_len]+dataset[(i+1)*train_len:]
        train_file = folder_name+"/_train"+ str(i)+ ".xyz"
        test_file = folder_name+ "/_test"+ str(i) + ".xyz"
        gap_file = folder_name+ "/_GAP"+ str(i)+ ".xml"
        quip_file = folder_name+ "/"+str(i)+"_quip.xyz"
        write(train_file , train)
        write(test_file, test)
        print("Files written.")
        train_model_from_object(gap_file, train_file, energy_key, hyperparams)
        print("Set " + str(i)+ " trained.")
        command = "quip E=T F=T atoms_filename="+ test_file + " param_filename=" + gap_file +" | grep AT | sed 's/AT//' > "  + quip_file
        print(command)
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        mae = analyzeOne(quip_file,test_file, energy_key)
        maes.append(mae)
        print("mae:")
        print(mae)
    amae = sum(maes)/len(maes)
    if (savefig):
        labels = range(1,21) 
        plt.plot(labels, maes, '-o', label = "MAE")
        plt.ylabel('MAE(kcal/mol)')
        plt.xlabel('n')
        plt.title('cross-validation, average MAE = ' + amae)
        plt.savefig(savefig)
        plt.show()
    return amae

#cross_validate("../data/schrodinger_lattice.xyz", 20, "FEP_Hydration_dG", "../data/schrodinger_cross_validate" )

        
        
