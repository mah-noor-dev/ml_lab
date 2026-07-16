# task4_abalone.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
try:
    df = pd.read_csv('abalone.data', header=None, 
                     names=['Sex', 'Length', 'Diameter', 'Height', 'Whole_weight', 'Shucked_weight', 'Viscera_weight', 'Shell_weight', 'Rings'])
except:
    # Option 2: Synthetic data (for demo)
    np.random.seed(42)
    n = 2000
    df = pd.DataFrame({
        'Length': np.random.uniform(0.1, 0.8, n),
        'Diameter': np.random.uniform(0.1, 0.6, n),
        'Height': np.random.uniform(0.01, 0.2, n),
        'Whole_weight': np.random.uniform(0.01, 2.5, n),
        'Rings': np.random.randint(1, 30, n)
    })
    df['Sex'] = np.random.choice(['M', 'F', 'I'], n)
# Preprocess
df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
X = df.drop('Rings', axis=1)
y = df['Rings']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)
# Test different K values
k_values = [1, 3, 5, 7, 9, 11, 13, 15]
mse_scores = []
for k in k_values:
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train, y_train)
    mse_scores.append(mean_squared_error(y_test, knn.predict(X_test)))
best_k = k_values[np.argmin(mse_scores)]
knn_best = KNeighborsRegressor(n_neighbors=best_k)
knn_best.fit(X_train, y_train)
y_pred = knn_best.predict(X_test)
print("="*50)
print("TASK 4: Abalone Dataset - KNN Regression")
print("="*50)
print(f"Optimal K: {best_k}")
print(f"MSE: {mean_squared_error(y_test, y_pred):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):.4f}")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
# Plot
plt.plot(k_values, mse_scores, 'ro-')
plt.axvline(best_k, color='b', linestyle='--', label=f'Best K={best_k}')
plt.xlabel('K Value')
plt.ylabel('Mean Squared Error')
plt.title('KNN Regression - MSE vs K')
plt.legend()
plt.savefig('task4_mse_plot.png')
plt.show()