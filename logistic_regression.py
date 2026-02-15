# Logistic Regression Example
import numpy as np
from sklearn.linear_model import LogisticRegression

# Sample dataset
# Hours studied vs pass(1)/fail(0)
X = np.array([[1], [2], [3], [4], [5]])
y = np.array([0, 0, 0, 1, 1])

# Create model
model = LogisticRegression()

# Train model
model.fit(X, y)

# Predict
prediction = model.predict([[3]])

print("Logistic Regression Prediction (Pass=1, Failil=0):", prediction[0])