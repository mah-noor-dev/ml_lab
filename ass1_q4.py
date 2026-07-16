from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
# Load dataset
iris = load_iris()
X = iris.data
y = iris.target
# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)
# Accuracy
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))
# Test samples
sample1 = [[5.1,3.5,1.4,0.2]]
sample2 = [[6.0,3.0,4.8,1.8]]
pred1 = model.predict(sample1)
pred2 = model.predict(sample2)
print("Sample 1 prediction:", iris.target_names[pred1][0])
print("Sample 2 prediction:", iris.target_names[pred2][0])