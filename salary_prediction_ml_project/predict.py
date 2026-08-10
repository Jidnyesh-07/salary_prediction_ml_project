import os
import joblib
import pandas as pd

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "salary_model.pkl")

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Model not found. Run train_model.py first.")
    return joblib.load(MODEL_PATH)

def predict_salary(education, job_role, location, experience_years, skills_count, previous_salary):
    model = load_model()
    sample = pd.DataFrame([{
        "education": education,
        "job_role": job_role,
        "location": location,
        "experience_years": float(experience_years),
        "skills_count": int(skills_count),
        "previous_salary": float(previous_salary)
    }])
    prediction = model.predict(sample)[0]
    return round(float(prediction), 2)

if __name__ == "__main__":
    result = predict_salary(
        "Bachelor's",
        "Software Developer",
        "Pune",
        3,
        6,
        450000
    )
    print(f"Predicted Salary: ₹{result:,.0f}")
