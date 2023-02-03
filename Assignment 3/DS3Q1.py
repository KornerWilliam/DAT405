import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Loading data into a Pandas DataFrame
df = pd.read_csv('data_assignment3.csv')

# Converting the data into NumPy arrays
phi = np.array(df['phi'])
psi = np.array(df['psi'])

# Creating scatter plot
# plt.scatter(x = phi, y= psi, s=0.5)
# plt.title('Distribution of phi and psi combinations')
# plt.xlabel("Phi")
# plt.ylabel("Psi")
# plt.show()

# Creating 2D-histogram
plt.hist2d(phi, psi, bins=int(len(phi)/100))
plt.title('2D-histogram for the distribution of phi and psi combinations')
plt.xlabel('Phi')
plt.ylabel('Psi')
plt.show()