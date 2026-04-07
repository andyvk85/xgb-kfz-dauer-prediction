import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

# Set max_columns to None to display all columns
pd.set_option('display.max_columns', None)

# 1. Synthetic data generation (toy example for prototyping)
rng = np.random.default_rng(42)
n_samples = 5000

job_types = np.array(["oil_change", "brake_repair", "engine_diagnosis",
                      "tire_replacement", "battery_replacement"])
mechanics = np.array(["A", "B", "C", "D"])

df = pd.DataFrame({
    "job_type": rng.choice(job_types, size=n_samples, p=[0.25, 0.25, 0.2, 0.2, 0.1]),
    "car_age_years": rng.uniform(0, 20, size=n_samples),
    "mileage_km": rng.uniform(5_000, 250_000, size=n_samples),
    "mechanic": rng.choice(mechanics, size=n_samples),
    "mechanic_experience_years": rng.uniform(1, 20, size=n_samples),
    "hour_of_day": rng.integers(8, 18, size=n_samples),  # workshop open 8–18
    "day_of_week": rng.integers(0, 5, size=n_samples),   # 0=Mon,...,4=Fri
    "is_warranty_job": rng.integers(0, 2, size=n_samples),
    "is_complex_job": rng.integers(0, 2, size=n_samples)
})

# Create a synthetic "true" duration function (in minutes)
base_duration = (
    20  # base
    + (df["job_type"] == "oil_change") * 10
    + (df["job_type"] == "tire_replacement") * 25
    + (df["job_type"] == "battery_replacement") * 30
    + (df["job_type"] == "brake_repair") * 60
    + (df["job_type"] == "engine_diagnosis") * 90
)

# older cars & high mileage tend to be slower
base_duration += 0.7 * df["car_age_years"] + 0.0001 * df["mileage_km"]

# more experienced mechanics are faster
base_duration -= 1.5 * df["mechanic_experience_years"]

# complex jobs add time
base_duration += df["is_complex_job"] * 40

# small weekday/hour effects (e.g., Mondays slower)
base_duration += (df["day_of_week"] == 0) * 10  # Monday
base_duration += ((df["hour_of_day"] >= 16) & (df["hour_of_day"] <= 17)) * 5

# add noise
noise = rng.normal(0, 10, size=n_samples)
duration_minutes = np.clip(base_duration + noise, 10, None)  # min 10 minutes

df["duration_minutes"] = duration_minutes

print(df.head())


# 2. Define features and target
target = "duration_minutes"
X = df.drop(columns=[target])
y = df[target]

categorical_features = ["job_type", "mechanic", "day_of_week", "hour_of_day"]
numeric_features = [col for col in X.columns if col not in categorical_features]

# 3. Preprocessing: one-hot encode categoricals, pass-through numerics
categorical_transformer = OneHotEncoder(handle_unknown="ignore")

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", categorical_transformer, categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)

# 4. Define XGBoost regressor
xgb_reg = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1
)

# 5. Build pipeline: preprocessing + model
model = Pipeline(steps=[
    ("preprocess", preprocessor),
    ("regressor", xgb_reg)
])

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 7. Fit model
model.fit(X_train, y_train)

# 8. Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)

print(f"MAE:  {mae:.2f} minutes")
print(f"RMSE: {rmse:.2f} minutes")

# 9. Example: predicting duration for a new job
new_job = pd.DataFrame([{
    "job_type": "brake_repair",
    "car_age_years": 8.0,
    "mileage_km": 120_000,
    "mechanic": "B",
    "mechanic_experience_years": 5.0,
    "hour_of_day": 10,
    "day_of_week": 2,   # Wednesday
    "is_warranty_job": 0,
    "is_complex_job": 1
}])
print(new_job.head())

predicted_duration = model.predict(new_job)[0]
print(f"Predicted duration: {predicted_duration:.1f} minutes")