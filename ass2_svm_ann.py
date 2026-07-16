# svm_ann.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix

# Load data
df = pd.read_csv('canada_per_capita_income.csv')

# Use correct column names
income_column = 'per capita income (US$)'
year_column = 'year'

# Create binary target
median_income = df[income_column].median()
df['income_class'] = (df[income_column] > median_income).astype(int)

# Features
X = df[[year_column]].values
y = df['income_class'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "="*50)
print("SVM RESULTS")
print("="*50)

# SVM
svm = SVC(kernel='rbf', random_state=42)
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)

acc_svm = accuracy_score(y_test, y_pred_svm)
prec_svm = precision_score(y_test, y_pred_svm)
f1_svm = f1_score(y_test, y_pred_svm)
cm_svm = confusion_matrix(y_test, y_pred_svm)

print(f"Accuracy:  {acc_svm:.4f}")
print(f"Precision: {prec_svm:.4f}")
print(f"F1 Score:  {f1_svm:.4f}")
print(f"\nConfusion Matrix:")
print(cm_svm)

print("\n" + "="*50)
print("ANN PERCEPTRON RESULTS")
print("="*50)

# ANN Perceptron
ann = MLPClassifier(hidden_layer_sizes=(10,), activation='relu', max_iter=1000, random_state=42)
ann.fit(X_train_scaled, y_train)
y_pred_ann = ann.predict(X_test_scaled)

acc_ann = accuracy_score(y_test, y_pred_ann)
prec_ann = precision_score(y_test, y_pred_ann)
f1_ann = f1_score(y_test, y_pred_ann)
cm_ann = confusion_matrix(y_test, y_pred_ann)

print(f"Accuracy:  {acc_ann:.4f}")
print(f"Precision: {prec_ann:.4f}")
print(f"F1 Score:  {f1_ann:.4f}")
print(f"\nConfusion Matrix:")
print(cm_ann)