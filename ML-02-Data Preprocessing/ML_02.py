#pip install pyod 
import os
import numpy as np
from sklearn.cluster import KMeans
from pyod.utils.data import evaluate_print
from sklearn.metrics import confusion_matrix,cohen_kappa_score,f1_score
from scipy import signal
import matplotlib.pyplot as plt
import pickle
import pandas as pd

channels = 32
seconds = 0.5    # Size of each segment we want
fs = 256.0         # Dtaset eeg sampling rate
data_portion = 1
save_model = False

df = pd.read_csv(r'C:\Users\user\Downloads\features_raw.csv')
print(df.head())
#df = pd.read_csv('features_raw.csv')
#df = pd.read_csv(r'C:\Users\SW02\Downloads\features_raw.csv')
