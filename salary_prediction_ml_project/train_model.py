import os
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE = os.path.dirname(__file__)
data_path = os.path.join(BASE, "dataset", "salary_data.csv")
model_path = os.path.join(BASE, "models", "salary_model.pkl")

df = pd.read_csv(data_path)

X = df.drop("salary", axis=1)
y = df["salary"]

categorical = ["education", "job_role", "location"]
numeric = ["experience_years", "skills_count", "previous_salary"]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numeric)
])

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=14,
    random_state=42,
    n_jobs=-1
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

pipeline.fit(X_train, y_train)
predictions = pipeline.predict(X_test)

print(f"MAE: ₹{mean_absolute_error(y_test, predictions):,.0f}")
print(f"R² Score: {r2_score(y_test, predictions):.3f}")

os.makedirs(os.path.dirname(model_path), exist_ok=True)
joblib.dump(pipeline, model_path)
print(f"Model saved to: {model_path}")
