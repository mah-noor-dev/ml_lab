import pandas as pd                           # for data handling
import numpy as np                            # for numerical operations
from sklearn.preprocessing import StandardScaler   # for feature scaling
from sklearn.preprocessing import LabelEncoder     # for encoding text data
from sklearn.model_selection import train_test_split   # for splitting dataset
from sklearn.linear_model import LogisticRegression    # logistic regression model
from sklearn.svm import SVC                            # support vector machine
from sklearn.ensemble import RandomForestClassifier    # random forest model
from sklearn.decomposition import PCA             # PCA algorithm
from sklearn.metrics import accuracy_score        # for accuracy calculation
df = pd.read_csv("heart.csv")                    # loading dataset
print(df.head())                                 # showing first 5 rows
print(df.info())                                 # displaying dataset info
numeric_cols = df.select_dtypes(include=np.number).columns   # selecting numeric columns
for col in numeric_cols:                         # loop through columns
    mean = df[col].mean()                       # calculating mean
    std = df[col].std()                         # calculating standard deviation
    z_score = (df[col] - mean) / std            # applying z-score formula
    df = df[(z_score < 3) & (z_score > -3)]     # removing outliers
print(df.shape)                                 # printing updated shape
le = LabelEncoder()                             # creating encoder object
for col in df.select_dtypes(include='object').columns:   # loop through text columns
    df[col] = le.fit_transform(df[col])         # converting text into numbers
print(df.head())                                # displaying updated dataset
X = df.drop("target", axis=1)
y = df["target"]                          # storing target column
scaler = StandardScaler()                       # creating scaler object
X_scaled = scaler.fit_transform(X)              # scaling input data
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,                                   # scaled input data
    y,                                          # target values
    test_size=0.2,                              # 20% testing data
    random_state=30                             # fixed random value
)
lr_model = LogisticRegression(max_iter=1000)    # creating logistic model
lr_model.fit(X_train, y_train)                  # training model
lr_pred = lr_model.predict(X_test)              # predicting test data
print("Logistic Regression Accuracy :", accuracy_score(y_test, lr_pred))   # displaying accuracy
svm_model = SVC()                               # creating svm model
svm_model.fit(X_train, y_train)                 # training svm model
svm_pred = svm_model.predict(X_test)            # predicting values
print("SVM Accuracy :", accuracy_score(y_test, svm_pred))   # displaying accuracy
rf_model = RandomForestClassifier()             # creating random forest model
rf_model.fit(X_train, y_train)                  # training random forest
rf_pred = rf_model.predict(X_test)              # predicting test data
print("Random Forest Accuracy :", accuracy_score(y_test, rf_pred))   # displaying accuracy
pca = PCA(0.95)                                 # retaining 95% variance
X_pca = pca.fit_transform(X_scaled)             # transforming dataset
print(X_scaled.shape)                           # original dimensions
print(X_pca.shape)                              # reduced dimensions
X_train_pca, X_test_pca, y_train, y_test = train_test_split(
    X_pca,                                      # PCA transformed data
    y,                                          # target values
    test_size=0.2,                              # 20% testing data
    random_state=30                             # fixed random value
)
lr_model.fit(X_train_pca, y_train)              # training model again
lr_pred_pca = lr_model.predict(X_test_pca)      # predicting values
print("LR Accuracy After PCA :", accuracy_score(y_test, lr_pred_pca))   # displaying accuracy
svm_model.fit(X_train_pca, y_train)             # training svm again
svm_pred_pca = svm_model.predict(X_test_pca)    # predicting values
print("SVM Accuracy After PCA :", accuracy_score(y_test, svm_pred_pca))   # displaying accuracy
rf_model.fit(X_train_pca, y_train)              # training random forest again
rf_pred_pca = rf_model.predict(X_test_pca)      # predicting values
print("RF Accuracy After PCA :", accuracy_score(y_test, rf_pred_pca))   # displaying accuracy