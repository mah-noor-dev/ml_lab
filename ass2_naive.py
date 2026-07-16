# naive_bayes.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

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

# Naive Bayes
nb = GaussianNB()
nb.fit(X_train_scaled, y_train)
y_pred = nb.predict(X_test_scaled)

# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n" + "="*50)
print("NAIVE BAYES RESULTS")
print("="*50)
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nConfusion Matrix:")
print(cm)

# Get probabilities
y_proba = nb.predict_proba(X_test_scaled)

# Plot results
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Plot 1: Actual vs Predicted
axes[0].scatter(X_test, y_test, color='blue', label='Actual', alpha=0.7)
axes[0].scatter(X_test, y_pred, color='red', marker='x', label='Predicted', alpha=0.7)
axes[0].set_xlabel('Year', fontsize=12)
axes[0].set_ylabel('Income Class (0=Low, 1=High)', fontsize=12)
axes[0].set_title('Naive Bayes - Actual vs Predicted', fontsize=14)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Probability distribution
axes[1].hist(y_proba[y_test==0][:, 1], bins=5, alpha=0.5, color='blue', label='Actual Low Income')
axes[1].hist(y_proba[y_test==1][:, 1], bins=5, alpha=0.5, color='red', label='Actual High Income')
axes[1].set_xlabel('Probability of High Income', fontsize=12)
axes[1].set_ylabel('Frequency', fontsize=12)
axes[1].set_title('Naive Bayes - Probability Distribution', fontsize=14)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('naive_bayes_results.png', dpi=300)
plt.show()