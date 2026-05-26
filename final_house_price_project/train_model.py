import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

print("Starting training...")

# Load dataset
df = pd.read_csv("train.csv")

# Select features
features = [
    "GrLivArea",
    "BedroomAbvGr",
    "FullBath",
    "HalfBath",
    "GarageCars",
    "TotalBsmtSF",
    "YearBuilt",
    "OverallQual",
    "OverallCond",
    "LotArea"
]

target = "SalePrice"

# Keep required columns
data = df[features + [target]].copy()

# Handle missing values
data.fillna(data.median(numeric_only=True), inplace=True)

# Split data
X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
preds = model.predict(X_test)

print("\n===== MODEL PERFORMANCE =====")
print("MAE:", mean_absolute_error(y_test, preds))
print("R2:", r2_score(y_test, preds))

# Save model
joblib.dump(model, "model.pkl")

print("\n✅ Model saved as model.pkl")