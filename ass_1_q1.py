import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("canada_per_capita_income.csv")

# Features and target
X = df[['year']]
y = df['per capita income (US$)']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict income for 2020
prediction = model.predict([[2020]])
print("Predicted income for 2020:", prediction[0])

# Plot data and regression line
plt.scatter(df['year'], y, color='blue')
plt.plot(df['year'], model.predict(X), color='red')
plt.scatter(2020, prediction, color='green', marker='*')

plt.xlabel("Year")
plt.ylabel("Per Capita Income (US$)")
plt.title("Canada Per Capita Income Prediction")
plt.show()
print("Dataset shape:", df.shape)