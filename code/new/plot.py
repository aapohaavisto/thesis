import pickle
import matplotlib.pyplot as plt
import numpy as np
with open("mae.pkl", "rb") as f:
    mae =pickle.load(f)
with open("std.pkl", "rb") as f: 
    std=pickle.load(f) 
labels = list(mae.keys()) 
values = list(mae.values()) 
labels1 = list(std.keys()) 
values1 = list(std.values())
values2 = []
for i in values1:
    values2.append(np.mean(i))
plt.plot(labels, values, '-o', label = "MAE")
plt.plot(labels1, values2, '-o', label = "mSTD")
plt.ylabel('MAE(kcal/mol)') 
plt.xlabel('Percentage in a bootstrap')
plt.legend()
 
plt.title('Mean Absolute error vs. Mean standard deviation') 
plt.savefig('MAE_diff_std') 
plt.show()