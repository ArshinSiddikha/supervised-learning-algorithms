# Linear Regression Example
import numpy as np
from sklearn.linear_model import LinearRegression

# Sample dataset
# Hours studied vs marks scored
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([35, 40, 50, 55, 60])

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict
predicted = model.predict([[6]])

print("Linear Regression Prediction for 6 hours study:", predicted[0])