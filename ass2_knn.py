# knn.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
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

# Try different k values
k_values = [3, 5, 7, 9]
print("\n" + "="*50)
print("KNN RESULTS")
print("="*50)

best_k = 5
best_acc = 0

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"k={k}: Accuracy = {acc:.4f}")
    if acc > best_acc:
        best_acc = acc
        best_k = k

# Final model with best k
knn = KNeighborsClassifier(n_neighbors=best_k)
knn.fit(X_train_scaled, y_train)
y_pred = knn.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print(f"\nBest K = {best_k}")
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nConfusion Matrix:")
print(cm)

# Optional: Plot k vs accuracy
k_range = range(1, 15)
accuracies = []
for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, y_pred))

plt.figure(figsize=(10, 5))
plt.plot(k_range, accuracies, 'bo-')
plt.xlabel('k Value', fontsize=12)
plt.ylabel('Accuracy', fontsize=12)
plt.title('KNN - Accuracy vs k Value', fontsize=14)
plt.grid(True, alpha=0.3)
plt.savefig('knn_accuracy_plot.png', dpi=300)
plt.show()