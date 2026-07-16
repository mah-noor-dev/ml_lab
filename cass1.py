import pandas as pd
import numpy as np

# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv('online_shoppers_intention.csv')

print("First 5 rows:")
print(df.head())

print(f"\nDataset Shape: {df.shape[0]} observations, {df.shape[1]} features")

print("\nData Types and Missing Values:")
print(df.info())

# =========================
# 2. Identify Feature Types
# =========================
numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_cols = df.select_dtypes(include=['object', 'bool']).columns.tolist()

print(f"\nNumerical Features: {numerical_cols}")
print(f"Categorical Features: {categorical_cols}")

# =========================
# 3. Data Preprocessing
# =========================

# Handle missing values
df = df.dropna()

# Convert categorical to numerical (One-Hot Encoding)
df_processed = pd.get_dummies(df, columns=['Month', 'VisitorType', 'Weekend'], drop_first=True)

# Separate features and target
X = df_processed.drop('Revenue', axis=1)
y = df_processed['Revenue'].astype(int)

print("\nPreprocessing complete.")
print("Feature matrix shape:", X.shape)

# =========================
# 4. Train-Test Split
# =========================
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 5. Decision Tree
# =========================
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
dt_acc = accuracy_score(y_test, dt_pred)

print(f"\nDecision Tree Accuracy: {dt_acc:.4f}")

# =========================
# 6. Naïve Bayes
# =========================
from sklearn.naive_bayes import GaussianNB

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)
nb_acc = accuracy_score(y_test, nb_pred)

print(f"Naïve Bayes Accuracy: {nb_acc:.4f}")

# =========================
# 7. KNN
# =========================
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Model
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)
knn_acc = accuracy_score(y_test, knn_pred)

print(f"KNN Accuracy: {knn_acc:.4f}")

# =========================
# 8. Comparison Table
# =========================
results = pd.DataFrame({
    'Algorithm': ['Decision Tree', 'Naïve Bayes', 'KNN'],
    'Accuracy': [dt_acc, nb_acc, knn_acc]
})

print("\nModel Comparison Table:")
print(results)

# Best Model
best_model = results.iloc[results['Accuracy'].idxmax()]
print(f"\nBest Model: {best_model['Algorithm']} with accuracy {best_model['Accuracy']:.4f}")