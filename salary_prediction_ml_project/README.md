# Salary Prediction System — Machine Learning Module

A portfolio/academic machine-learning module that predicts annual salary from education, job role, location, years of experience, skill count, and previous salary.

## Machine Learning
- Pandas / NumPy
- Scikit-learn
- One-hot encoding for categorical features
- Random Forest Regression
- Train/test split
- MAE and R² evaluation
- Joblib model persistence

## Dataset
`dataset/salary_data.csv` contains a synthetic educational dataset generated for this project. It should not be treated as real-world salary-market data.

## Run

### 1. Create environment
```bash
python -m venv venv
```

Windows:
```bash
venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
python train_model.py
```

### 4. Test prediction
```bash
python predict.py
```

### 5. Start API
```bash
python app.py
```

API runs at `http://127.0.0.1:5000`.

## API example

POST `/predict`

JSON:
```json
{
  "education": "Bachelor's",
  "job_role": "Software Developer",
  "location": "Pune",
  "experience_years": 3,
  "skills_count": 6,
  "previous_salary": 450000
}
```

Example response:
```json
{
  "predicted_salary": 650000,
  "currency": "INR",
  "formatted_salary": "₹650,000"
}
```

## Important
The predictions are estimates from the provided synthetic training data. For a real deployment, replace the dataset with a properly sourced, representative salary dataset and validate the model for accuracy and fairness.
