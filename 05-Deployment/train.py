#!/usr/bin/env python
# coding: utf-8


#pip install pandas numpy scikit-learn matplotlib seaborn


#import the necessary libraries

import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score


# setting model parameters
C = 1
n_splits = 5
output_file = f'model_C={C}.bin'


# data preparation
df = pd.read_csv('data-week-3.csv')



df.columns = df.columns.str.lower().str.replace(' ', '_')

# include both object and pandas string dtype
categorical_columns = list(df.select_dtypes(include=['object', 'string']).columns)

for c in categorical_columns:
    df[c] = df[c].str.lower().str.replace(' ', '_')



# convert totalcharges column to numerical
df.totalcharges = pd.to_numeric(df.totalcharges, errors = 'coerce')

df.totalcharges = df.totalcharges.fillna(0)


# normalize churn to lowercase and convert to int (case-insensitive)
df.churn = df.churn.str.lower()
df.churn = (df.churn == 'yes').astype(int)


# data splitting

df_full_train, df_test = train_test_split(df, test_size=0.2, random_state=1)

df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=1)

numerical = ['tenure', 'monthlycharges', 'totalcharges']

categorical = ['gender', 'seniorcitizen', 'partner', 'dependents',
       'phoneservice', 'multiplelines', 'internetservice',
       'onlinesecurity', 'onlinebackup', 'deviceprotection', 'techsupport',
       'streamingtv', 'streamingmovies', 'contract', 'paperlessbilling',
       'paymentmethod']



# training
def train(df_train, y_train, C=1.0):
    dicts = df_train[categorical + numerical].to_dict(orient = 'records')

    dv = DictVectorizer(sparse =True)
    X_train = dv.fit_transform(dicts)

    model = LogisticRegression(C=C, max_iter=2000)
    model.fit(X_train, y_train)

    return dv, model

def predict(df, dv, model):
    dicts = df[categorical + numerical].to_dict(orient='records')

    X = dv.transform(dicts)
    y_pred = model.predict_proba(X)[:, 1]

    return y_pred



# validation
print (f'doing validation with C={C}')

# show overall class distribution
counts = df_full_train.churn.value_counts().sort_index()
print('Overall class distribution in df_full_train:')
for cls, cnt in counts.items():
    print(f'  class {cls}: {cnt} samples')

kfold = StratifiedKFold(n_splits = n_splits, shuffle = True, random_state=1)

scores = []

fold = 0

y_full_train = df_full_train.churn.values

for train_idx, val_idx in kfold.split(df_full_train, y_full_train):
    df_train = df_full_train.iloc[train_idx]
    df_val = df_full_train.iloc[val_idx]

    y_train = df_train.churn.values
    y_val = df_val.churn.values

    # diagnostic: show class counts for this fold
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    unique_val, counts_val = np.unique(y_val, return_counts=True)
    print(f'Fold {fold}: train class counts -> {dict(zip(unique_train, counts_train))}; val class counts -> {dict(zip(unique_val, counts_val))}')

    if np.unique(y_train).size < 2:
        print(f'  WARNING: fold {fold} training set contains only one class. Skipping this fold.')
        fold += 1
        continue

    dv, model = train(df_train, y_train, C=C)
    y_pred = predict(df_val, dv, model)

    auc = roc_auc_score(y_val, y_pred)
    scores.append(auc)

    print(f'auc on fold {fold} is {auc}')
    fold += 1

if len(scores) == 0:
    print('\nERROR: No valid folds were processed. Consider reducing `n_splits` or using different splitting (e.g., group/stratify).')
else:
    print('\nvalidation result:')
    print('C=%s %.3f +- %.3f' %(C, np.mean(scores), np.std(scores)))



scores



dv, model = train(df_full_train, df_full_train.churn.values, C=1.0)
y_pred = predict(df_test, dv, model)

y_test = df_test.churn.values
auc = roc_auc_score(y_test, y_pred)
auc



#saving the model with pickle
with open(output_file, 'wb') as f_out:
    pickle.dump((dv, model), f_out)

print(f'the model is saved to {output_file}')




