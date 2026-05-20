from flask import Flask, request, jsonify
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model and encoders at startup
model = pickle.load(open("model.pkl", "rb"))
le_education = pickle.load(open("le_education.pkl", "rb"))
le_jobrole = pickle.load(open("le_jobrole.pkl", "rb"))
le_salary = pickle.load(open("le_salary.pkl", "rb"))

@app.route('/', methods=['GET'])
def home():
    return jsonify({
        "message": "Employee Salary Prediction API",
        "endpoint": "/predict",
        "method": "POST",
        "input_fields": [
            "years_of_experience (int)",
            "education_level (Bachelor/Master/PhD)",
            "job_role (Engineer/Manager/Analyst/Designer/Scientist)",
            "working_hours_per_week (int)"
        ]
    })

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Validate required fields
        required = ['years_of_experience', 'education_level', 'job_role', 'working_hours_per_week']
        for field in required:
            if field not in data:
                return jsonify({"error": f"Missing field: {field}"}), 400

        years_exp = int(data['years_of_experience'])
        education = data['education_level'].strip()
        job_role = data['job_role'].strip()
        hours = int(data['working_hours_per_week'])

        # Encode categorical values
        try:
            edu_encoded = le_education.transform([education])[0]
        except ValueError:
            return jsonify({
                "error": f"Invalid education_level '{education}'",
                "valid_values": list(le_education.classes_)
            }), 400

        try:
            role_encoded = le_jobrole.transform([job_role])[0]
        except ValueError:
            return jsonify({
                "error": f"Invalid job_role '{job_role}'",
                "valid_values": list(le_jobrole.classes_)
            }), 400

        # Prepare input
        features = np.array([[years_exp, edu_encoded, role_encoded, hours]])

        # Predict
        prediction_encoded = model.predict(features)[0]
        prediction_label = le_salary.inverse_transform([prediction_encoded])[0]

        # Confidence probabilities
        proba = model.predict_proba(features)[0]
        confidence = round(float(max(proba)) * 100, 2)

        return jsonify({
            "input": {
                "years_of_experience": years_exp,
                "education_level": education,
                "job_role": job_role,
                "working_hours_per_week": hours
            },
            "predicted_salary_category": prediction_label,
            "confidence_percent": confidence
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)