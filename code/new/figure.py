from analyze import analyze
import matplotlib.pyplot as plt
import numpy as np
import math
import pickle

with open("mae.pkl", "rb") as f:
        mae = pickle.load(f)
with open("std.pkl", "rb") as f:
        std = pickle.load( f)
labels = list(mae.keys())
values = list(mae.values())
labels1 = list(mae.keys())
values1 = list(mae.values())


    #Make a plot with the real value, std as error and the predicted value

plt.figure()
plt.plot(labels, values, '-o', label = "MAE")
plt.plot(labels1, values1, '-o', label = "STD")
plt.ylabel('MAE(kcal/mol)')
plt.xlabel('Percentage in a bootstrap')
plt.title('GAP vs. FreeSolv')
plt.legend()
plt.savefig('MAE_schrodinger')
plt.show()