
import matplotlib.pyplot as plt
import pickle


with open("mae.pkl", "rb") as f:
    mae = pickle.load(f)
labels = list(mae.keys())
values = list(mae.values())

plt.plot(labels, values, '-o')
plt.ylabel('Value')
plt.xlabel('Percentage in a bootstrap')
plt.title('Mean Absolute error')
plt.savefig('MAE')

plt.show()