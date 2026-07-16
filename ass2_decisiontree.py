# decision_tree.py
import pandas as pd
import numpy as np
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('canada_per_capita_income.csv')

# Use correct column names
income_column = 'per capita income (US$)'
year_column = 'year'

# Create binary target: 1 if income > median else 0
median_income = df[income_column].median()
df['income_class'] = (df[income_column] > median_income).astype(int)

# Features and target
X = df[[year_column]].values
y = df['income_class'].values

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Decision Tree
dt = DecisionTreeClassifier(max_depth=3, random_state=42)
dt.fit(X_train, y_train)
# Predict
y_pred = dt.predict(X_test)
# Metrics
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
print("\n" + "="*50)
print("DECISION TREE RESULTS")
print("="*50)
print(f"Accuracy:  {acc:.4f}")
print(f"Precision: {prec:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"\nConfusion Matrix:")
print(cm)
# Graphical Decision Tree
plt.figure(figsize=(12, 8))
plot_tree(dt, feature_names=['Year'], class_names=['Low Income', 'High Income'], 
          filled=True, rounded=True, fontsize=10)
plt.title("Decision Tree - Canada Income Classification", fontsize=16, fontweight='bold')
plt.savefig('decision_tree_graph.png', dpi=300, bbox_inches='tight')
plt.show()