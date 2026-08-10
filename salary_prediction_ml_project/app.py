from flask import Flask, request, jsonify
from flask_cors import CORS
from predict import predict_salary

app = Flask(__name__)
CORS(app)

@app.get("/")
def home():
    return jsonify({
        "message": "Salary Prediction API is running",
        "endpoint": "POST /predict"
    })

@app.post("/predict")
def predict():
    try:
        data = request.get_json()

        required = [
            "education", "job_role", "location",
            "experience_years", "skills_count", "previous_salary"
        ]
        missing = [key for key in required if key not in data]
        if missing:
            return jsonify({"error": f"Missing fields: {', '.join(missing)}"}), 400

        salary = predict_salary(
            data["education"],
            data["job_role"],
            data["location"],
            data["experience_years"],
            data["skills_count"],
            data["previous_salary"]
        )

        return jsonify({
            "predicted_salary": salary,
            "currency": "INR",
            "formatted_salary": f"₹{salary:,.0f}"
        })
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
