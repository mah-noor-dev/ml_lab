# task5_svm.py
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
# Load data
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(digits.data, digits.target, test_size=0.2, random_state=42)
# Compare kernels
svm_linear = SVC(kernel='linear', random_state=42)
svm_linear.fit(X_train, y_train)
acc_linear = accuracy_score(y_test, svm_linear.predict(X_test))
svm_rbf = SVC(kernel='rbf', random_state=42)
svm_rbf.fit(X_train, y_train)
acc_rbf = accuracy_score(y_test, svm_rbf.predict(X_test))
print("="*50)
print("TASK 5: Digits Dataset - SVM")
print("="*50)
print(f"Linear Kernel Accuracy: {acc_linear:.4f}")
print(f"RBF Kernel Accuracy: {acc_rbf:.4f}")
# Hyperparameter tuning
param_grid = {'C': [0.1, 1, 10], 'gamma': [0.001, 0.01, 0.1]}
grid = GridSearchCV(SVC(kernel='rbf', random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)
print(f"\nBest Parameters: {grid.best_params_}")
print(f"Best Accuracy (tuned): {grid.best_score_:.4f}")
# Final evaluation
y_pred = grid.best_estimator_.predict(X_test)
final_acc = accuracy_score(y_test, y_pred)
print(f"Test Accuracy: {final_acc:.4f}")
print(f"\nImprovement: {(final_acc - acc_rbf)*100:.2f}%")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
# Confusion Matrix
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Greens')
plt.title(f'SVM Confusion Matrix (C={grid.best_params_["C"]}, gamma={grid.best_params_["gamma"]})')
plt.savefig('task5_cm.png')
plt.show()