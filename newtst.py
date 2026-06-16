import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn import metrics

df = pd.read_csv(r'train.csv')
dz = pd.read_csv(r'test.csv')
df.head()
df.shape
df.info()
# mean value of "Item_Weight" column
df['X2'].mean()
dz['X2'].mean()
df['X2'].fillna(df['X2'].mean(), inplace=True)
dz['X2'].fillna(dz['X2'].mean(), inplace=True)
# mode of "Outlet_Size" column
df['X9'].mode()
dz['X9'].mode()
mode_of_Outlet_size = df.pivot_table(values='X9', columns='X11', aggfunc=(lambda x: x.mode()[0]))
mode_of_Outlet_sizez = dz.pivot_table(values='X9', columns='X11', aggfunc=(lambda x: x.mode()[0]))

miss_values = df['X9'].isnull() 
df.loc[miss_values, 'X9'] = df.loc[miss_values,'X11'].apply(lambda x: mode_of_Outlet_size[x])
dz.loc[miss_values, 'X9'] = dz.loc[miss_values,'X11'].apply(lambda x: mode_of_Outlet_sizez[x])

df.replace({'X3': {'low fat':'Low Fat','LF':'Low Fat', 'reg':'Regular'}}, inplace=True)
dz.replace({'X3': {'low fat':'Low Fat','LF':'Low Fat', 'reg':'Regular'}}, inplace=True)
df['X3'].value_counts()
le = LabelEncoder()
df['X3'] = le.fit_transform(df['X3'])
dz['X3'] = le.fit_transform(dz['X3'])
df['X9'] = le.fit_transform(df['X9'])
dz['X9'] = le.fit_transform(dz['X9'])
df['X11'] = le.fit_transform(df['X11'])
dz['X11'] = le.fit_transform(dz['X11'])
df['X1'] = le.fit_transform(df['X1'])
dz['X1'] = le.fit_transform(dz['X1'])
df['X7'] = le.fit_transform(df['X7'])
dz['X7'] = le.fit_transform(dz['X7'])
df['X10'] = le.fit_transform(df['X10'])
dz['X10'] = le.fit_transform(dz['X10'])
df['X5'] = le.fit_transform(df['X5'])
dz['X5'] = le.fit_transform(dz['X5'])
Y = df['Y']
X = df.drop(columns=['Y'])
model = XGBRegressor()
model.fit(X, Y)
y_pred = model.predict(dz)
test = pd.read_csv(r'sample_submission.csv')
test['Y'] = y_pred
test.to_csv(r'submission_final.csv', index=False)
print(test.head())