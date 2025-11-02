# graph based on gender and count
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

sns.countplot(x=df['Gender'])
plt.show()
sns.histplot(df['Age'],kde=True)

sns.histplot(df['Annual Income (k$)'],kde=True)

sns.histplot(df['Spending Score (1-100)'],kde=True)

# corr = df.corr()
corr = df.select_dtypes(include=['number']).corr()
df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})