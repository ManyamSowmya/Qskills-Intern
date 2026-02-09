import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load Dataset

data = pd.read_csv("data/train.csv")

# Select Features and Target

features = [
    "OverallQual",   # overall material and finish quality
    "GrLivArea",     # above ground living area (sq ft)
    "TotalBsmtSF",   # total basement area
    "BedroomAbvGr",  # number of bedrooms
    "FullBath",      # number of full bathrooms
    "Neighborhood"  # location feature
]

target = "SalePrice"

X = data[features]
y = data[target]

# Handle Categorical & Numerical Features

categorical_features = ["Neighborhood"]
numerical_features = list(set(features) - set(categorical_features))

preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)

# Create Model Pipeline

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

# Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model

model.fit(X_train, y_train)

# Predictions

y_pred = model.predict(X_test)

# Evaluation Metrics

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)
print("Model Performance:")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R² Score: {r2:.4f}")
