# ============================================================
#   BioSense — ML Disease Prediction API
#   Deploy on Render.com as a Web Service
#   GPREC ECE | Batch 21 | Section B
#
#   Endpoints:
#   GET  /              → Health check
#   GET  /predict       → Fetch latest ThingSpeak data + predict
#   POST /predict/manual → Send sensor values manually + predict
#   GET  /history       → Last 20 predictions
# ============================================================

from flask import Flask, jsonify, request
import numpy as np
import requests
import joblib
import os
import json
from datetime import datetime
from collections import deque

# ML model imports
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)

# ============================================================
#   CONFIGURATION (set these as Environment Variables on Render)
# ============================================================
THINGSPEAK_CHANNEL_ID   = os.environ.get("THINGSPEAK_CHANNEL_ID",  "YOUR_CHANNEL_ID")
THINGSPEAK_READ_API_KEY = os.environ.get("THINGSPEAK_READ_API_KEY", "YOUR_READ_API_KEY")

# ============================================================
#   LABEL DEFINITIONS
# ============================================================
LABELS = {
    0: "Normal",
    1: "Mild Risk - Monitor",
    2: "Fever Suspected",
    3: "Low SpO2 - Hypoxia Risk",
    4: "Cardiac Anomaly",
    5: "Fall Detected",
    6: "Multiple Risk Factors"
}

SEVERITY = {
    0: "normal",
    1: "warning",
    2: "warning",
    3: "danger",
    4: "danger",
    5: "danger",
    6: "danger"
}

# ============================================================
#   IN-MEMORY PREDICTION HISTORY (last 20)
# ============================================================
history = deque(maxlen=20)

# ============================================================
#   FEATURE COLUMNS
# ============================================================
FEATURE_COLS = [
    'heart_rate', 'spo2', 'skin_temp',
    'accel_x', 'accel_y', 'accel_z',
    'steps', 'fall_detected',
    'accel_magnitude', 'hr_in_zone', 'spo2_risk'
]

# ============================================================
#   SYNTHETIC TRAINING DATA
# ============================================================
def generate_training_data(n=5000):
    np.random.seed(42)
    data = []
    conditions = ['normal','fever','hypoxia','tachycardia','bradycardia','fall','multi']
    weights    = [0.50, 0.15, 0.10, 0.08, 0.07, 0.05, 0.05]

    for _ in range(n):
        c = np.random.choice(conditions, p=weights)

        if c == 'normal':
            hr,spo2,temp = np.random.normal(75,8), np.random.normal(98,1), np.random.normal(36.5,0.3)
            ax,ay,az = np.random.normal(0,.5), np.random.normal(0,.5), np.random.normal(9.8,.3)
            steps, fall, label = np.random.randint(0,300), 0, 0
        elif c == 'fever':
            hr,spo2,temp = np.random.normal(90,10), np.random.normal(97,1), np.random.normal(38.5,.5)
            ax,ay,az = np.random.normal(0,.4), np.random.normal(0,.4), np.random.normal(9.8,.3)
            steps, fall, label = np.random.randint(0,100), 0, 2
        elif c == 'hypoxia':
            hr,spo2,temp = np.random.normal(88,12), np.random.normal(91,2), np.random.normal(36.6,.4)
            ax,ay,az = np.random.normal(0,.6), np.random.normal(0,.6), np.random.normal(9.8,.5)
            steps, fall, label = np.random.randint(0,50), 0, 3
        elif c == 'tachycardia':
            hr,spo2,temp = np.random.normal(115,10), np.random.normal(97,1.5), np.random.normal(36.8,.4)
            ax,ay,az = np.random.normal(0,1), np.random.normal(0,1), np.random.normal(9.8,.5)
            steps, fall, label = np.random.randint(50,500), 0, 4
        elif c == 'bradycardia':
            hr,spo2,temp = np.random.normal(42,5), np.random.normal(96,2), np.random.normal(36.3,.4)
            ax,ay,az = np.random.normal(0,.3), np.random.normal(0,.3), np.random.normal(9.8,.2)
            steps, fall, label = np.random.randint(0,30), 0, 4
        elif c == 'fall':
            hr,spo2,temp = np.random.normal(95,15), np.random.normal(96,2), np.random.normal(36.5,.5)
            ax,ay,az = np.random.normal(0,8), np.random.normal(0,8), np.random.normal(9.8,8)
            steps, fall, label = np.random.randint(0,50), 1, 5
        else:
            hr,spo2,temp = np.random.normal(108,12), np.random.normal(92,2), np.random.normal(38,.8)
            ax,ay,az = np.random.normal(0,2), np.random.normal(0,2), np.random.normal(9.8,2)
            steps, fall, label = np.random.randint(0,100), np.random.choice([0,1]), 6

        accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
        hr_zone   = 1 if 60 <= hr <= 100 else 0
        spo2_risk = 1 if spo2 < 94 else 0
        data.append([
            max(0,hr), max(0,min(100,spo2)), max(30,temp),
            ax, ay, az, max(0,steps), fall,
            accel_mag, hr_zone, spo2_risk, label
        ])
    return data

# ============================================================
#   TRAIN MODEL ON STARTUP
# ============================================================
def train_model():
    print("[BioSense] Training ML model...")
    raw   = generate_training_data(5000)
    X     = np.array([r[:11] for r in raw])
    y     = np.array([r[11]  for r in raw])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    model  = RandomForestClassifier(n_estimators=200, max_depth=12,
                                     class_weight='balanced', random_state=42, n_jobs=-1)
    model.fit(X_tr_s, y_tr)
    acc = model.score(X_te_s, y_te)
    print(f"[BioSense] Model trained. Accuracy: {acc*100:.1f}%")
    return model, scaler, round(acc*100, 1)

# Train on startup
MODEL, SCALER, MODEL_ACCURACY = train_model()

# ============================================================
#   PREDICT HELPER
# ============================================================
def run_prediction(hr, spo2, temp, ax, ay, az, steps, fall):
    accel_mag = np.sqrt(ax**2 + ay**2 + az**2)
    hr_zone   = 1 if 60 <= hr <= 100 else 0
    spo2_risk = 1 if spo2 < 94 else 0

    features = np.array([[hr, spo2, temp, ax, ay, az,
                           steps, fall, accel_mag, hr_zone, spo2_risk]])
    features_scaled = SCALER.transform(features)

    label      = int(MODEL.predict(features_scaled)[0])
    proba      = MODEL.predict_proba(features_scaled)[0].tolist()
    confidence = round(float(proba[label]) * 100, 1)

    result = {
        "timestamp":   datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        "inputs": {
            "heart_rate":    round(hr, 1),
            "spo2":          round(spo2, 1),
            "skin_temp":     round(temp, 1),
            "accel_x":       round(ax, 3),
            "accel_y":       round(ay, 3),
            "accel_z":       round(az, 3),
            "steps":         int(steps),
            "fall_detected": int(fall)
        },
        "prediction": {
            "label":       label,
            "condition":   LABELS[label],
            "severity":    SEVERITY[label],
            "confidence":  confidence,
            "probabilities": {LABELS[i]: round(p*100, 1) for i, p in enumerate(proba)}
        }
    }

    # Generate alert messages
    alerts = []
    if temp > 37.5:   alerts.append("High skin temperature — possible fever")
    if spo2 < 94:     alerts.append("Low SpO2 — possible hypoxia")
    if hr > 100:      alerts.append("Tachycardia — high heart rate")
    if hr > 0 and hr < 50: alerts.append("Bradycardia — low heart rate")
    if fall == 1:     alerts.append("Fall event detected")
    result["alerts"] = alerts

    history.appendleft(result)
    return result

# ============================================================
#   FETCH FROM THINGSPEAK
# ============================================================
def fetch_thingspeak():
    url = (f"https://api.thingspeak.com/channels/"
           f"{THINGSPEAK_CHANNEL_ID}/feeds/last.json"
           f"?api_key={THINGSPEAK_READ_API_KEY}")
    r    = requests.get(url, timeout=10)
    data = r.json()
    return (
        float(data.get('field1') or 0),
        float(data.get('field2') or 0),
        float(data.get('field3') or 0),
        float(data.get('field4') or 0),
        float(data.get('field5') or 0),
        float(data.get('field6') or 0),
        int(float(data.get('field7') or 0)),
        int(float(data.get('field8') or 0)),
    )

# ============================================================
#   ROUTES
# ============================================================

@app.route('/')
def home():
    return jsonify({
        "service":      "BioSense ML Prediction API",
        "college":      "GPREC ECE | Batch 21 | Section B",
        "status":       "running",
        "model":        "Random Forest Classifier",
        "accuracy":     f"{MODEL_ACCURACY}%",
        "endpoints": {
            "GET  /predict":        "Fetch ThingSpeak + predict",
            "POST /predict/manual": "Send sensor data + predict",
            "GET  /history":        "Last 20 predictions",
            "GET  /health":         "Service health check"
        }
    })


@app.route('/health')
def health():
    return jsonify({"status": "ok", "timestamp": datetime.utcnow().isoformat()})


@app.route('/predict', methods=['GET'])
def predict_live():
    """Fetch latest reading from ThingSpeak and predict."""
    if "YOUR" in THINGSPEAK_CHANNEL_ID:
        return jsonify({"error": "ThingSpeak not configured. Set env variables."}), 400
    try:
        hr, spo2, temp, ax, ay, az, steps, fall = fetch_thingspeak()
        result = run_prediction(hr, spo2, temp, ax, ay, az, steps, fall)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/predict/manual', methods=['POST'])
def predict_manual():
    """
    Send sensor values manually as JSON body.
    Example:
    {
        "heart_rate": 75,
        "spo2": 98,
        "skin_temp": 36.5,
        "accel_x": 0.1,
        "accel_y": 0.2,
        "accel_z": 9.8,
        "steps": 150,
        "fall_detected": 0
    }
    """
    try:
        d     = request.get_json()
        hr    = float(d.get('heart_rate',   75))
        spo2  = float(d.get('spo2',         98))
        temp  = float(d.get('skin_temp',  36.5))
        ax    = float(d.get('accel_x',     0.0))
        ay    = float(d.get('accel_y',     0.0))
        az    = float(d.get('accel_z',     9.8))
        steps = int(d.get('steps',           0))
        fall  = int(d.get('fall_detected',   0))
        result = run_prediction(hr, spo2, temp, ax, ay, az, steps, fall)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route('/history', methods=['GET'])
def get_history():
    return jsonify({
        "count":   len(history),
        "history": list(history)
    })


# ============================================================
#   MAIN
# ============================================================
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
