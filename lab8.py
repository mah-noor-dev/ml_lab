import pandas as pd
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

# Load dataset
iris = datasets.load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

# Add flower names
df['flower_name'] = df.target.apply(lambda x: iris.target_names[x])

# Check data
print(df.head())
print(df[45:55])

# Split dataset by class
df0 = df[:50]       # Setosa
df1 = df[50:100]    # Versicolor
df2 = df[100:]      # Virginica

# ----------- PLOT 1 -----------
# Sepal length vs Sepal width
plt.figure()
plt.xlabel('Sepal Length')
plt.ylabel('Sepal Width')
plt.scatter(df0['sepal length (cm)'], df0['sepal width (cm)'], color="green", marker='+')
plt.scatter(df1['sepal length (cm)'], df1['sepal width (cm)'], color="blue", marker='.')
plt.title("Sepal Length vs Width")
plt.show()

# ----------- PLOT 2 -----------
# Petal length vs Petal width
plt.figure()
plt.xlabel('Petal Length')
plt.ylabel('Petal Width')
plt.scatter(df0['petal length (cm)'], df0['petal width (cm)'], color="green", marker='+')
plt.scatter(df1['petal length (cm)'], df1['petal width (cm)'], color="blue", marker='.')
plt.title("Petal Length vs Width")
plt.show()

# ----------- TRAIN SVM -----------

# Features and labels
X = df.drop(['target', 'flower_name'], axis='columns')
y = df['target']

# Train test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("Train size:", len(X_train))
print("Test size:", len(X_test))

# Default model
model = SVC()
model.fit(X_train, y_train)

print("Default Accuracy:", model.score(X_test, y_test))

# Prediction
print("Prediction:", model.predict([[4.8, 3.0, 1.5, 0.3]]))

# ----------- PARAMETER TUNING -----------

# 1. Regularization (C)
model_C1 = SVC(C=1)
model_C1.fit(X_train, y_train)
print("C=1 Accuracy:", model_C1.score(X_test, y_test))

model_C10 = SVC(C=10)
model_C10.fit(X_train, y_train)
print("C=10 Accuracy:", model_C10.score(X_test, y_test))

# 2. Gamma
model_g = SVC(gamma=10)
model_g.fit(X_train, y_train)
print("Gamma=10 Accuracy:", model_g.score(X_test, y_test))

# 3. Kernel
model_linear_kernel = SVC(kernel='linear')
model_linear_kernel.fit(X_train, y_train)
print("Linear Kernel Accuracy:", model_linear_kernel.score(X_test, y_test))