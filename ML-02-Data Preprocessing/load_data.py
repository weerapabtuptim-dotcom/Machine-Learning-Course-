import os
import pandas as pd
import matplotlib.pyplot as plt 


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_set")


def load_data():
    return pd.read_csv(os.path.join(DATA_DIR, "eeg_dataset.csv"))


if __name__ == "__main__":
    df = load_data()







'''
features = ["eeg_mean","eeg_std","eeg_max","eeg_min"]
print(df[features].describe().round(2))
print(df["stress"].value_counts())
df[features].boxplot()
plt.title("Raw features (before scaling)")
plt.ylabel("value")
plt.show()
'''

"""
Scaling
import numpy as np
x= np.array([60,70,80])
print(x.mean())
print(x-x.mean())
print(x.std())
"""


"""
#Z-score 
import numpy as np
from sklearn.preprocessing import StandardScaler
x= np.array([[-0.3],[0],[0.3]])
print(StandardScaler().fit_transform(x).round(2).ravel())
"""
