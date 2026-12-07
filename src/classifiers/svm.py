import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

df = pd.read_csv("UCMF_analysis.csv")
# x is the features and y is the target variable
x = df.drop(columns=['normal_x_anormal'])
y = df['normal_x_anormal']
