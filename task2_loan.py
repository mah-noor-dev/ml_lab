# task2_loan.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# Create synthetic loan data (realistic)
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    'income': np.random.randint(20000, 150000, n),
    'loan_amount': np.random.randint(5000, 500000, n),
    'credit_score': np.random.randint(300, 850, n),
    'employment_years': np.random.randint(0, 40, n),
    'education': np.random.choice(['Graduate', 'Not Graduate'], n)
})
# Target: not fully paid if risk factors exist
df['not_fully_paid'] = ((df['credit_score'] < 600) | (df['employment_years'] < 2)).astype(int)
# Encode categorical
df['education'] = LabelEncoder().fit_transform(df['education'])
# Train model
X_train, X_test, y_train, y_test = train_test_split(df.drop('not_fully_paid', axis=1), df['not_fully_paid'], test_size=0.3, random_state=42)
nb = GaussianNB()
nb.fit(X_train, y_train)
y_pred = nb.predict(X_test)
print("="*50)
print("TASK 2: Loan Dataset - Naive Bayes")
print("="*50)
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
print(f"Precision: {precision_score(y_test, y_pred):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred):.4f}")
print(f"\n% of 'Not Fully Paid': {df['not_fully_paid'].mean()*100:.1f}%")