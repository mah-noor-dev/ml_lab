# task1_wine.py
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
# Load & split
wine = load_wine()
X_train, X_test, y_train, y_test = train_test_split(wine.data, wine.target, test_size=0.3, random_state=42)
# Gaussian NB
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred_gaussian = gnb.predict(X_test)
acc_gaussian = accuracy_score(y_test, y_pred_gaussian)
# Multinomial NB (scale data)
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
mnb = MultinomialNB()
mnb.fit(X_train_scaled, y_train)
y_pred_multinomial = mnb.predict(X_test_scaled)
acc_multinomial = accuracy_score(y_test, y_pred_multinomial)
print("="*50)
print("TASK 1: Wine Dataset - Naive Bayes")
print("="*50)
print(f"Gaussian NB Accuracy: {acc_gaussian:.4f}")
print(f"Multinomial NB Accuracy: {acc_multinomial:.4f}")
# Better model
if acc_gaussian >= acc_multinomial:
    best_model = "GaussianNB"
    y_pred = y_pred_gaussian
else:
    best_model = "MultinomialNB"
    y_pred = y_pred_multinomial
print(f"\n Better Model: {best_model}")
print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=wine.target_names)}")
# Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues', 
            xticklabels=wine.target_names, yticklabels=wine.target_names)
plt.title('Confusion Matrix - Wine Dataset')
plt.savefig('task1_cm.png')
plt.show()