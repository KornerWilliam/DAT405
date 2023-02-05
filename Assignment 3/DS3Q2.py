import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from kneed import KneeLocator

# Loading data into a Pandas DataFrame
df = pd.read_csv('data_assignment3.csv')
df = df[['phi', 'psi']]

phi = np.array(df['phi'])
psi = np.array(df['psi'])

data = np.column_stack((phi,psi))


# Choosing k = 3
means = []
inertias = []

for k in range(1,10):
    kmeans = KMeans(n_clusters = k)
    kmeans.fit(data)
    means.append(k)
    inertias.append(kmeans.inertia_)


#Generating elbow plot
plt.plot(means,inertias)
plt.xlabel("Nr of clusters")
plt.ylabel("Inertia")

plt.show()

kn = KneeLocator(means, inertias, curve='convex', direction='decreasing')
print(f"The elbow is located at", kn.knee) #3

plot_kmeams = KMeans(n_clusters= 3)
label = plot_kmeams.fit_predict(df)

plt.scatter(data[:, 0], data[:, 1], c=label, s=6, cmap='viridis')
plt.ylabel('psi')
plt.xlabel('phi')
plt.title(f'Kmeans plot with nr of clusters: 3')
plt.show()




