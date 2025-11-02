import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import warnings
# %matplotlib inline
warnings.filterwarnings('ignore')


df = pd.read_csv('/TY project\sem 6\Mall_Customers.csv')
df.head()

# statistical info
df.describe()

# datatype info
df.info()


sns.histplot(df['Age'],kde=True)

sns.histplot(df['Annual Income (k$)'],kde=True)

sns.histplot(df['Spending Score (1-100)'],kde=True)


corr = df.select_dtypes(include=['number']).corr()

sns.heatmap(corr, annot=True, cmap='coolwarm')

df.head()

# cluster on 2 features
df1 = df[['Annual Income (k$)', 'Spending Score (1-100)']]
df1.head()


sns.scatterplot(x=df1['Annual Income (k$)'], y=df1['Spending Score (1-100)'])
plt.show()