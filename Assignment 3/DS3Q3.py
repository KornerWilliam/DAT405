import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

# Loading data into a Pandas DataFrame
df = pd.read_csv('data_assignment3.csv')
check_df = df[['residue name', 'phi', 'psi']]
df = check_df[['phi', 'psi']]

phi = np.array(df['phi'])
psi = np.array(df['psi'])
data = np.column_stack((phi,psi))

eps= 10
min_samples= 100

dbscan = DBSCAN(eps = eps, min_samples= min_samples)
dbscan.fit(data)
predicted = dbscan.fit_predict(data)

plt.scatter(data[:,0], data[:,1], c=predicted, cmap='Paired', s=10)
plt.title(f'Epsilon ={eps} Min samples = {min_samples}')
plt.xlabel('phi')
plt.ylabel('psi')
plt.show()

outliers = data[dbscan.labels_ == -1]
outliers_df = pd.DataFrame(outliers, columns=['phi', 'psi'])
result = pd.merge(check_df, outliers_df, on=['phi', 'psi'], how='inner')
counts = result['residue name'].value_counts()
colors = np.array([(np.random.rand(), np.random.rand(), np.random.rand()) for i in range(len(counts))])
counts.plot.bar(color=colors, legend=False)
plt.ylabel('Count')
plt.xlabel('Residue name')
plt.show()
