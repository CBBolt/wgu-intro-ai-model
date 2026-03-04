import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# Load dataset
data = pd.read_csv("../data/DQN1_Dataset.csv")

# Define feature set (X) and target variable (y)
# X consists of different weather-related features and other attributes
X = data[['tempmax', 'tempmin', 'temp', 'feelslikemax', 'feelslikemin', 'feelslike', 'pm2.5', 'no2', 'co2', 'dew',
          'humidity', 'precip', 'precipprob', 'precipcover', 'windgust', 'windspeed', 'winddir', 'pressure',
          'cloudcover', 'visibility', 'solarradiation', 'solarenergy', 'uvindex', 'month', 'dayOfWeek', 'isWeekend',
          'heatIndex', 'tempRange', 'severityScore']]

# y is the target variable that we're trying to predict (health risk score)
y = data['healthRiskScore']

# Split the data into training and test sets (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Define and initialize the Linear Regression model
model = LinearRegression()

# Train the model using the training data (X_train and y_train)
model.fit(X_train, y_train)

# Use the trained model to make predictions on the test set
y_pred = model.predict(X_test)

# Calculate Root Mean Squared Error (RMSE) to evaluate model accuracy
# RMSE gives an indication of how much error there is in the predictions (lower values are better)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("RMSE:", rmse)

# Calculate Mean Absolute Percentage Error (MAPE) to evaluate model accuracy
# MAPE gives the percentage of error, helping to understand the model's accuracy in terms of relative error
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
print("MAPE:", mape)


