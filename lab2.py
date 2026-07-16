import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

np.random.seed(42)
x=np.random.rand(50,1)*100
y=3.5 * x + np.random.randn(50,1)*20
model=LinearRegression()
model.fit(x,y)
y_pred=model.predict(x)


print("slope (coefficient):", model.coef_[0][0])
print("intercept efficient:", model.intercept_[0])

plt.figure(figsize=(10,15))
plt.scatter(x,y,color='blue',label='Data points ')
plt.plot(x,y_pred,color='red',label='Regression line')
plt.title('Linear Regression Example')
plt.xlabel('X values')
plt.ylabel('Y values')
plt.legend()
plt.grid(True)
plt.show()
