from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)

# Load model
churn_model = pickle.load(open("churn.pkl", "rb"))

# Load encoders
le_gender = pickle.load(open("le_gender.pkl", "rb"))
le_contract = pickle.load(open("le_contract.pkl", "rb"))

@app.route('/predict-churn', methods=['POST'])
def predict_churn():
    data = request.json

    # Encode categorical values
    gender = le_gender.transform([data['gender']])[0]
    contract = le_contract.transform([data['contract']])[0]

    # Prepare features
    features = [[
        gender,
        data['age'],
        data['tenure'],
        data['monthly_charges'],
        data['total_charges'],
        contract
    ]]

    # Predict
    prediction = churn_model.predict(features)

    # Return result
    return jsonify({
        "churn": int(prediction[0])
    })

# Run app
if __name__ == "__main__":
    app.run(debug=True)
    
    import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)