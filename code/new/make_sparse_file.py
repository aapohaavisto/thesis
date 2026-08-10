from ase.io import read, write
from ase import Atoms
import random
import re
import pickle

def make_sparse_file(input_file, output_file, dims, num_sparse):
    print("Making sparse file!")
    print(f"output: {output_file}")
    print(dims)
    input_file = input_file #jos datat on data eikä new-folderissa
    with open(input_file,"r") as fin, open (output_file, "w") as fout:
        n = 0
        total = 0
        for line in fin:
            
            if (n%dims == 0):
                total +=1
                n = 0
                fout.write("1\n")
            fout.write(line)
            n+=1
    print("Sparse file made! " +str(total) + " sparse points made!")


def make_sparse_files(gap_file):
    map = []
    with open(gap_file, "r") as f:
        lines = f.readlines()  # read all lines so we can skip easily

    for i, line in enumerate(lines):
        if "<gpCoordinates label" in line:
            # --- extract label and dimensions ---
            pattern1 = r'label="([^"]+)"\s+dimensions="([^"]+)"'
            match1 = re.search(pattern1, line)
            if match1:
                #print(line)
                #print("match1")
                filename = match1.group(1)
                dimensions = int(match1.group(2))
        
            # --- skip 3 lines to find n_sparseX and sparseX_filename ---
            #target_line_index = i + 3
            #if target_line_index < len(lines):
                #target_line = lines[target_line_index]
            pattern2 = r'n_sparseX="(\d+)"\s+sparseX_filename="([^"]+)"'
            match2 = re.search(pattern2, line)
                #print(target_line)
            if match2:
                #print("match2")
                n_sparse = int(match2.group(1))
                sparse_filename = match2.group(2)

            target_line_index = i + 1
            if target_line_index < len(lines):
                target_line = lines[target_line_index]
                #print(target_line)
                pattern = r'<descriptor>(.+)</descriptor>'
                match3 = re.search(pattern, target_line)
                if match3:
                    #print("match3")
                    descriptor_text = match3.group(1)
                else:
                    target_line_index = i + 2
                    target_line = lines[target_line_index]
                    #print(target_line)
                    match3 = re.search(pattern, target_line)
                    if match3:
                        #print("match3")
                        descriptor_text = match3.group(1)

            # --- print or store results ---
            output_filename = sparse_filename + ".fixed"
            #print(filename, dimensions, n_sparse, sparse_filename)
            map.append([sparse_filename,dimensions, n_sparse, descriptor_text, output_filename])

    for a in map:
        make_sparse_file(a[0], a[4], a[1], a[2])
    return map



#make_sparse_file("GAP3.xml.sparseX.GAP_2026_5_15_180_15_16_47_5152", "train_sparse", 3275, 10)
list = make_sparse_files("GAP3.xml")
print("sparse files made!")
 #Save to file
print(len(list))
with open("my_list.pkl", "wb") as f:
    pickle.dump(list, f)

