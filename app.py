from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from flask import Flask, jsonify, render_template_string, request
app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.joblib"
MODEL_PATH = BASE_DIR / "xgb_model.ubj"

preprocessor = joblib.load(PREPROCESSOR_PATH)
booster = xgb.Booster()
booster.load_model(str(MODEL_PATH))


HTML_PAGE = """
<!doctype html>
<html>
<head>
  <title>PaySim Fraud Detection</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 680px; margin: 40px auto; padding: 0 16px; }
    label { display: block; margin-top: 10px; font-weight: bold; }
    input, select { width: 100%; padding: 8px; margin-top: 4px; box-sizing: border-box; }
    button { margin-top: 16px; padding: 10px 18px; font-size: 16px; cursor: pointer; }
    .result { margin-top: 20px; padding: 14px; border: 1px solid #ccc; background: #f9f9f9; }
  </style>
</head>
<body>
  <h2>Fraud Detection System</h2>
  <form method="post" action="/">
    <label>step</label>
    <input type="number" step="any" name="step" value="{{ form_data.get('step', 1) }}" required>

    <label>type</label>
    <select name="type">
      {% for t in ['TRANSFER', 'CASH_OUT', 'PAYMENT', 'CASH_IN', 'DEBIT'] %}
        <option value="{{ t }}" {% if form_data.get('type') == t %}selected{% endif %}>{{ t }}</option>
      {% endfor %}
    </select>

    <label>amount</label>
    <input type="number" step="any" name="amount" value="{{ form_data.get('amount', 10000) }}" required>

    <label>oldbalanceOrg</label>
    <input type="number" step="any" name="oldbalanceOrg" value="{{ form_data.get('oldbalanceOrg', 10000) }}" required>

    <label>newbalanceOrig</label>
    <input type="number" step="any" name="newbalanceOrig" value="{{ form_data.get('newbalanceOrig', 0) }}" required>

    <label>oldbalanceDest</label>
    <input type="number" step="any" name="oldbalanceDest" value="{{ form_data.get('oldbalanceDest', 0) }}" required>

    <label>newbalanceDest</label>
    <input type="number" step="any" name="newbalanceDest" value="{{ form_data.get('newbalanceDest', 10000) }}" required>

    <button type="submit">Predict Fraud</button>
  </form>

  {% if prediction is not none %}
    <div class="result">
      <strong>Fraud Probability:</strong> {{ "%.4f"|format(probability) }}<br>
      <strong>Prediction:</strong> {{ "FRAUD (1)" if prediction == 1 else "NOT FRAUD (0)" }}
    </div>
  {% endif %}
</body>
</html>
"""


def build_feature_df(raw_data:dict) -> pd.DataFrame:
    df = pd.DataFrame([raw_data])

    for col in ["step","amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "hour_of_day" not in df.columns and "step" in df.columns:
        df["hour_of_day"] = (df["step"] % 24).astype(int)

    if "sender_balance_error" not in df.columns and {"oldbalanceOrg", "newbalanceOrig", "amount"}.issubset(df.columns):
        df["sender_balance_error"] = df["oldbalanceOrg"] - df["newbalanceOrig"] - df["amount"]

    if "receiver_balance_error" not in df.columns and {"newbalanceDest", "oldbalanceDest", "amount"}.issubset(df.columns):
        df["receiver_balance_error"] = df["newbalanceDest"] - df["oldbalanceDest"] - df["amount"]

    if "is_sender_account_emptied" not in df.columns and {"oldbalanceOrg", "newbalanceOrig"}.issubset(df.columns):
        df["is_sender_account_emptied"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int)

    expected_cols = getattr(preprocessor, "feature_names_in_", None)
    if expected_cols is not None:
        for col in expected_cols:
            if col not in df.columns:
                df[col] = 0
        df = df[list(expected_cols)]
    return df


def predict_from_dict(raw_data: dict, threshold: float=0.5):
    features_df = build_feature_df(raw_data)
    transformed = preprocessor.transform(features_df)
    dmatrix = xgb.DMatrix(transformed)
    prob = float(booster.predict(dmatrix)[0])
    pred = int(prob >= threshold)
    return prob, pred

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    form_data = {}

    if request.method == "POST":
        form_data = request.form.to_dict()
        probability, prediction = predict_from_dict(form_data)

    return render_template_string(
        HTML_PAGE,
        form_data = form_data,
        prediction=prediction,
        probability = probability,
    )

@app.route("/predict", methods=["POST"])
def predict_api():
    payload = request.get_json(force=True)
    threshold = float(payload.get("threshold", 0.5))
    probability, prediction = predict_from_dict(payload, threshold=threshold)
    return jsonify({
        "fraud_probability":probability,
        "prediction":prediction,
        "label":"FRAUD" if prediction == 1 else "NOT_FRAUD",
    })

if __name__ == "__main__":
    app.run(debug=True)








