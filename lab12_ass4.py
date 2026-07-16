# ============================================
# LAB 12 - BAGGING (FIXED HEART DATASET)
# ============================================

# import libraries
import pandas as pd
import numpy as np

# preprocessing
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

# split data
from sklearn.model_selection import train_test_split

# models
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier

# evaluation
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report

# outlier removal
from scipy.stats import zscore


# ============================================
# LOAD DATASET
# ============================================

df = pd.read_csv("heart.csv")

# show data
print(df.head())

# shape
print(df.shape)

# null values
print(df.isnull().sum())


# ============================================
# OUTLIER REMOVAL
# ============================================

num_cols = df.select_dtypes(include=['int64', 'float64']).columns

z_scores = np.abs(zscore(df[num_cols]))

df = df[(z_scores < 3).all(axis=1)]

print(df.shape)


# ============================================
# ENCODING
# ============================================

le = LabelEncoder()

for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = le.fit_transform(df[col])


# ============================================
# SPLIT FEATURES & TARGET (FIXED)
# ============================================

X = df.drop("target", axis=1)
y = df["target"]


# ============================================
# SCALING
# ============================================

scaler = StandardScaler()
X = scaler.fit_transform(X)


# ============================================
# TRAIN TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ============================================
# SVM (STANDALONE)
# ============================================

svm = SVC()
svm.fit(X_train, y_train)

svm_pred = svm.predict(X_test)

print("\nSVM Accuracy:", accuracy_score(y_test, svm_pred))
print(classification_report(y_test, svm_pred))


# ============================================
# BAGGING WITH SVM
# ============================================

bag_svm = BaggingClassifier(
    estimator=SVC(),
    n_estimators=50,
    max_samples=0.8,
    random_state=42
)

bag_svm.fit(X_train, y_train)

bag_svm_pred = bag_svm.predict(X_test)

print("\nBagging SVM Accuracy:", accuracy_score(y_test, bag_svm_pred))
print(classification_report(y_test, bag_svm_pred))


# ============================================
# DECISION TREE (STANDALONE)
# ============================================

dt = DecisionTreeClassifier()
dt.fit(X_train, y_train)

dt_pred = dt.predict(X_test)

print("\nDecision Tree Accuracy:", accuracy_score(y_test, dt_pred))
print(classification_report(y_test, dt_pred))


# ============================================
# BAGGING WITH DECISION TREE
# ============================================

bag_dt = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=50,
    max_samples=0.8,
    random_state=42
)

bag_dt.fit(X_train, y_train)

bag_dt_pred = bag_dt.predict(X_test)

print("\nBagging Decision Tree Accuracy:", accuracy_score(y_test, bag_dt_pred))
print(classification_report(y_test, bag_dt_pred))


# ============================================
# FINAL COMPARISON
# ============================================

print("\n===== FINAL RESULTS =====")
print("SVM:", accuracy_score(y_test, svm_pred))
print("Bagging SVM:", accuracy_score(y_test, bag_svm_pred))
print("Decision Tree:", accuracy_score(y_test, dt_pred))
print("Bagging Decision Tree:", accuracy_score(y_test, bag_dt_pred))