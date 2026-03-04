import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error

# ==============================
# Load Dataset
# ==============================
data = pd.read_csv("../data/DQN1_Dataset.csv")

X = data[['tempmax', 'tempmin', 'temp', 'feelslikemax', 'feelslikemin', 'feelslike', 'pm2.5', 'no2', 'co2', 'dew',
          'humidity', 'precip', 'precipprob', 'precipcover', 'windgust', 'windspeed', 'winddir', 'pressure',
          'cloudcover', 'visibility', 'solarradiation', 'solarenergy', 'uvindex', 'month', 'dayOfWeek', 'isWeekend',
          'heatIndex', 'tempRange', 'severityScore']]

y = data['healthRiskScore']

# Split the data into: 80% Training Data, 20% Testing Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ==============================
# Evaluation Function
#
# This function is used to train each model and evaluate RMSE and MAPE for comparison
# ==============================
def evaluate_model(model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

    return rmse, mape


results = []

# =========================================
# Baseline Linear Regression
# =========================================
baseline = LinearRegression()
rmse, mape = evaluate_model(baseline, X_train, X_test, y_train, y_test)
results.append(["Baseline Linear Regression", rmse, mape])


# =========================================
# Optimization Technique 1: Scaling
#
# Ensures all features have a Mean of 0 and Standard Deviation of 1
# =========================================
scaled_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('lr', LinearRegression())
])

rmse, mape = evaluate_model(scaled_pipeline, X_train, X_test, y_train, y_test)
results.append(["Scaled Linear Regression", rmse, mape])


# =========================================
# Optimization Technique 2: Tuned Ridge (Grid Search)
# =========================================
ridge_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('ridge', Ridge())
])

param_grid = {'ridge__alpha': [0.01, 0.1, 1, 10, 100]}

grid = GridSearchCV(ridge_pipeline, param_grid, cv=5,
                    scoring='neg_root_mean_squared_error')

# Train grid search
grid.fit(X_train, y_train)

# Get best tuned model
best_model = grid.best_estimator_

# Evaluate tuned model
y_pred = best_model.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

results.append(["Tuned Ridge (Optimized)", rmse, mape])


# =========================================
# Regularization Technique 1: Ridge
#
# Ridge adds L2 penalty to reduce large coefficients
# =========================================
ridge = Ridge(alpha=1.0, random_state=42)
rmse, mape = evaluate_model(ridge, X_train, X_test, y_train, y_test)
results.append(["Ridge (L2)", rmse, mape])


# =========================================
# Regularization Technique 2: Lasso
#
# It can shrink some coefficients to zero, performing automatic feature selection
# =========================================
lasso = Lasso(alpha=0.1, random_state=42, max_iter=10000)
rmse, mape = evaluate_model(lasso, X_train, X_test, y_train, y_test)
results.append(["Lasso (L1)", rmse, mape])


# =========================================
# Ensemble Technique 1: Random Forest
#
# Uses bagging to reduce variance, making it robust to noise
# =========================================
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rmse, mape = evaluate_model(rf, X_train, X_test, y_train, y_test)
results.append(["Random Forest", rmse, mape])


# =========================================
# Ensemble Technique 2: Gradient Boosting
#
# Uses boosting (sequential learning) to reduce bias
# Note: Often achieves highest predictive accuracy
# =========================================
gb = GradientBoostingRegressor(n_estimators=100, random_state=42)
rmse, mape = evaluate_model(gb, X_train, X_test, y_train, y_test)
results.append(["Gradient Boosting", rmse, mape])


# ==============================
# Create Comparison Table
# ==============================
results_df = pd.DataFrame(results, columns=["Model", "RMSE", "MAPE"])

# Sort by RMSE (lower is better)
results_df = results_df.sort_values(by="RMSE")

print("\n===== MODEL PERFORMANCE COMPARISON =====")
print(results_df)

# Identify Best Model
best_model_name = results_df.iloc[0]["Model"]
print(f"\nBest Performing Model (Lowest RMSE): {best_model_name}")
