import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Create non-linear data
np.random.seed(0)
X = np.linspace(-3,3,100).reshape(-1,1)
y = X**2 + np.random.randn(100,1)

# Linear Regression
lin_model = LinearRegression()
lin_model.fit(X,y)
y_lin = lin_model.predict(X)

# Polynomial Regression (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly = poly.fit_transform(X)

poly_model = LinearRegression()
poly_model.fit(X_poly,y)
y_poly = poly_model.predict(X_poly)

# Plot
plt.scatter(X,y,label="Data")
plt.plot(X,y_lin,color="red",label="Linear Regression")
plt.plot(X,y_poly,color="green",label="Polynomial Regression")
plt.legend()
plt.title("Linear vs Polynomial Regression")
plt.show()