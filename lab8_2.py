from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
data = datasets.load_breast_cancer()
X = data.data
y = data.target

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 3. Model (SVM)
model = SVC(kernel='linear')   # simple rakhna abhi
model.fit(X_train, y_train)

# 4. Prediction
y_pred = model.predict(X_test)

# 5. Output
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))