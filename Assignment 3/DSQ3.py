import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from kneed import KneeLocator
from sklearn.cluster import DBSCAN

# Loading data into a Pandas DataFrame
df = pd.read_csv('data_assignment3.csv')
df = df[['phi', 'psi']]

phi = np.array(df['phi'])
psi = np.array(df['psi'])
data = np.column_stack((phi,psi))

eps= 5
min_samples= 150

dbscan = DBSCAN(eps = eps, min_samples= min_samples)
dbscan.fit(data)
predicted = dbscan.fit_predict(data)
plt.scatter(data[:,0], data[:,1], c=predicted, cmap='Paired', s=10)
plt.title(f'Epsilon ={eps} Min samples = {min_samples}')
plt.xlabel('phi')
plt.ylabel('psi')




plt.show()
