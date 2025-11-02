import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

df = pd.read_csv('/TY project\sem 6\Mall_Customers.csv')
df1 = df[['Annual Income (k$)', 'Spending Score (1-100)']]
df1.head()


from sklearn.cluster import KMeans
errors = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(df1)
    errors.append(kmeans.inertia_)
# plot the results for elbow method
plt.figure(figsize=(13,6))
plt.plot(range(1,11), errors)
plt.plot(range(1,11), errors, linewidth=3, color='red', marker='8')
plt.xlabel('No. of clusters')
plt.ylabel('WCSS')
plt.xticks(np.arange(1,11,1))
plt.show()


km = KMeans(n_clusters=5)
km.fit(df1)
y = km.predict(df1)
# df1['Label'] = y
df1 = df1.copy()
df1['Label'] = y
df1.head()

sns.scatterplot(x='Annual Income (k$)', y='Spending Score (1-100)', data=df1, hue='Label', s=50, palette=['red', 'green', 'brown', 'blue', 'orange'])