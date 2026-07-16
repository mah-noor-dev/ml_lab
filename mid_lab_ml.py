# 1
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

df=pd.read_csv('online.csv')

print(df.head())


print(df.isnull().sum())



df['TimeSpent'].fillna(df['TimeSpent'].mean(), inplace=True)
df['PagesVisited'].fillna(df['PagesVisited'].mean(), inplace=True)
df['PreviousPurchases'].fillna(df['PreviousPurchases'].median(), inplace=True)


scaler=StandardScaler()
features = ['TimeSpent', 'PagesVisited', 'PreviousPurchases']
df[features] = scaler.fit_transform(df[features])


X = df[['TimeSpent', 'PagesVisited', 'PreviousPurchases']]
y = df['Purchase']


X_train, X_test, y_train, y_test = train_test_split(X, y,
    test_size=0.2,     
    random_state=42,   
    stratify=y         
)

print(X_train.shape, X_test.shape)

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)

nb = GaussianNB()
nb.fit(X_train, y_train)

y_pred_knn = knn.predict(X_test)
y_pred_nb = nb.predict(X_test)

print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))
print()
print("Naive Bayes Accuracy:", accuracy_score(y_test, y_pred_nb))

cm_knn = confusion_matrix(y_test, y_pred_knn)
cm_nb = confusion_matrix(y_test, y_pred_nb)

print("KNN Confusion Matrix:", cm_knn)
print()
print("Naive Bayes Confusion Matrix:", cm_nb)

plt.scatter(df['TimeSpent'], df['Purchase'])
plt.xlabel("Time Spent")
plt.ylabel("Purchse")
plt.title("TimeSpent vs Purchase")
plt.show()