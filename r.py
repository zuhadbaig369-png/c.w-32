import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets, linear_model
from sklearn.metrics import mean_squared_error, r2_score

d_X, d_y = datasets.load_diabetes(return_X_y=True)
d_X = d_X[:, np.newaxis, 2]
d_X_train = d_X[:-20]
d_X_test = d_X[-20:]
d_y_train = d_y[:-20]
d_y_test = d_y[-20:]
regr = linear_model.LinearRegression()

regr.fit(d_X_train, d_y_train)

d_y_pred = regr.predict(d_X_test)

print("coefficients: \n", regr.coef_)
print("mean squared error: %.2f")
print("coefficient of determination: %.2f")
plt.scatter(d_X_test, d_y_test, color="black")
plt.plot(d_X_test, d_y_pred, color="blue", linewidth=3)
plt.xticks(())
plt.yticks(())
plt.show()