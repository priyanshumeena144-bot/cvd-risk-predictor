import json
import os
import re
import tempfile
from pathlib import Path

import joblib
import numpy as np


def _ensure_writable_keras_home():
    """Redirect KERAS_HOME to a writable temp folder if the default home is not writable."""
    if os.environ.get("KERAS_HOME"):
        return
    default_keras = Path.home() / ".keras"
    try:
        test_file = default_keras / ".write_test"
        default_keras.mkdir(parents=True, exist_ok=True)
        test_file.touch()
        test_file.unlink()
    except OSError:
        fallback = Path(tempfile.gettempdir()) / "keras_home"
        fallback.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(fallback)


def _pick(data, *keys, default=0):
    for key in keys:
        if key in data and data[key] not in (None, ""):
            return data[key]
    return default


def _to_flag(value):
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, float)):
        return 1 if value > 0 else 0
    if isinstance(value, str):
        norm = value.strip().lower()
        return 1 if norm in {"1", "true", "yes", "y", "m", "male"} else 0
    return 0


def _to_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


FEATURE_NAMES = [
    "male", "age", "education", "currentSmoker", "cigsPerDay",
    "BPMeds", "prevalentStroke", "prevalentHyp", "diabetes",
    "totChol", "sysBP", "diaBP", "BMI", "heartRate", "glucose",
]


class PredictionEngine:
    """Handle CVD risk predictions using the CNN-LSTM model and StandardScaler."""

    def __init__(self):
        self.model = None
        self.scaler = None
        self.model_name = None
        self.load_model_and_scaler()

    def load_model_and_scaler(self):
        """Load pre-trained model and scaler."""
        try:
            _ensure_writable_keras_home()
            from tensorflow import keras

            base_path = Path(__file__).resolve().parent.parent.parent

            for model_file in [
                "my_cnn_lstm_model.keras",
                "my_cnn_lstm_model_fixed.keras",
                "my_cnn_lstm_model_v4.h5",
                "my_cnn_lstm_model_v3.h5",
            ]:
                candidate = base_path / model_file
                if candidate.exists():
                    self.model = keras.models.load_model(str(candidate))
                    self.model_name = model_file
                    break

            scaler_path = base_path / "my_scaler.joblib"
            if scaler_path.exists():
                self.scaler = joblib.load(str(scaler_path))

        except Exception as e:
            print(f"Error loading model/scaler: {e}")
            self.model = None
            self.scaler = None

    def normalize_input(self, health_data):
        """Normalize incoming payload keys into the 15 canonical model features."""
        raw_gender = _pick(health_data, "male", "gender", default=1)
        if isinstance(raw_gender, str) and raw_gender.strip().lower() in {"f", "female", "0"}:
            male = 0
        elif isinstance(raw_gender, str) and raw_gender.strip().lower() in {"m", "male", "1"}:
            male = 1
        else:
            male = _to_flag(raw_gender)

        age = _to_float(_pick(health_data, "age", default=50), 50)
        education = _to_float(_pick(health_data, "education", default=2.0), 2.0)

        cigs_per_day = _to_float(_pick(health_data, "cigsPerDay", "cigarettes_per_day", "cigarettes", default=0), 0)
        smoking_raw = _pick(health_data, "currentSmoker", "current_smoker", "smoking", default=None)
        if smoking_raw is None:
            current_smoker = 1 if cigs_per_day > 0 else 0
        elif str(smoking_raw).strip() == "2":
            current_smoker = 1
        elif str(smoking_raw).strip() == "1" and "smoking" in health_data and "currentSmoker" not in health_data:
            # In legacy frontend select: 0=Never, 1=Quit, 2=Current
            current_smoker = 0
        else:
            current_smoker = _to_flag(smoking_raw)

        bp_meds = _to_flag(_pick(health_data, "BPMeds", "bp_meds", default=0))
        prevalent_stroke = _to_flag(_pick(health_data, "prevalentStroke", "prevalent_stroke", "stroke", default=0))
        prevalent_hyp = _to_flag(_pick(health_data, "prevalentHyp", "prevalent_hyp", "hypertension", default=0))
        diabetes = _to_flag(_pick(health_data, "diabetes", default=0))
        tot_chol = _to_float(_pick(health_data, "totChol", "cholesterol", default=200), 200)
        sys_bp = _to_float(_pick(health_data, "sysBP", "systolic_bp", default=120), 120)
        dia_bp = _to_float(_pick(health_data, "diaBP", "diastolic_bp", default=80), 80)
        bmi = _to_float(_pick(health_data, "BMI", "bmi", default=25.0), 25.0)
        heart_rate = _to_float(_pick(health_data, "heartRate", "heart_rate", default=75), 75)
        glucose = _to_float(_pick(health_data, "glucose", default=80), 80)

        return {
            "male": male,
            "age": age,
            "education": education,
            "currentSmoker": current_smoker,
            "cigsPerDay": cigs_per_day,
            "BPMeds": bp_meds,
            "prevalentStroke": prevalent_stroke,
            "prevalentHyp": prevalent_hyp,
            "diabetes": diabetes,
            "totChol": tot_chol,
            "sysBP": sys_bp,
            "diaBP": dia_bp,
            "BMI": bmi,
            "heartRate": heart_rate,
            "glucose": glucose,
        }

    def prepare_features(self, health_data):
        """Prepare 15 features in the exact order expected by the CNN-LSTM model."""
        norm = self.normalize_input(health_data)
        ordered = [norm[name] for name in FEATURE_NAMES]
        return np.array(ordered, dtype=float).reshape(1, -1), norm

    def predict(self, health_data):
        """Make CVD risk prediction."""
        if self.model is None or self.scaler is None:
            return {
                "error": "Model or scaler failed to load on the server.",
                "risk_score": None,
                "risk_percentage": None,
                "risk_category": "unknown",
            }

        try:
            features, norm = self.prepare_features(health_data)
            features_scaled = self.scaler.transform(features)
            reshaped = np.expand_dims(features_scaled, axis=2)

            prediction = self.model.predict(reshaped, verbose=0)
            risk_score = float(prediction[0][0])
            risk_percentage = round(risk_score * 100, 2)

            if risk_score > 0.5:
                risk_category = "high"
            elif risk_score > 0.3:
                risk_category = "medium"
            else:
                risk_category = "low"

            detailed_recs = self.get_detailed_recommendations(risk_score, norm)
            risk_factors = self.analyze_risk_factors(norm)
            risk_drivers = self.explain_risk_drivers(norm, risk_score)
            heart_age = self.estimate_heart_age(norm, risk_score)
            derived_vitals = self.compute_derived_vitals(norm)
            suggested_labs = self.suggest_lab_tests(norm, risk_category)

            return {
                "risk_score": risk_score,
                "risk_percentage": risk_percentage,
                "risk_category": risk_category,
                "recommendations": [f"{r['title']}: {r['description']}" for r in detailed_recs],
                "detailed_recommendations": detailed_recs,
                "risk_factors": risk_factors,
                "risk_drivers": risk_drivers,
                "heart_age": heart_age,
                "derived_vitals": derived_vitals,
                "suggested_labs": suggested_labs,
                "normalized_features": norm,
                "error": None,
            }

        except Exception as e:
            return {
                "error": str(e),
                "risk_score": None,
                "risk_percentage": None,
                "risk_category": "unknown",
            }

    def get_detailed_recommendations(self, prob, norm):
        """Generate personalized top 5 health recommendations matching app.py."""
        recommendations = []

        if prob > 0.5:
            recommendations.append({
                "title": "Immediate Medical Consultation",
                "description": "Schedule an appointment with your cardiologist or primary care physician as soon as possible for a comprehensive cardiovascular evaluation.",
            })

        if norm["currentSmoker"] == 1:
            recommendations.append({
                "title": "Quit Smoking",
                "description": "Smoking is a major risk factor. Consider smoking cessation programs or consult with your doctor about nicotine replacement therapy.",
            })

        bmi = norm["BMI"]
        if bmi > 30:
            recommendations.append({
                "title": "Weight Management",
                "description": f"Your BMI is {bmi:.1f} (obese range). Aim to reduce weight through balanced diet and regular exercise. Target BMI: 18.5-24.9.",
            })
        elif bmi > 25:
            recommendations.append({
                "title": "Maintain Healthy Weight",
                "description": f"Your BMI is {bmi:.1f} (overweight). Reducing weight by 5-10% can significantly improve cardiovascular health.",
            })

        sys_bp = norm["sysBP"]
        if sys_bp > 140:
            recommendations.append({
                "title": "Blood Pressure Management",
                "description": f"Your systolic BP is {sys_bp:.1f} mmHg (high). Consult your doctor about blood pressure management. Target: < 130/80 mmHg.",
            })
        elif sys_bp > 130:
            recommendations.append({
                "title": "Monitor Blood Pressure",
                "description": f"Your systolic BP is {sys_bp:.1f} mmHg (elevated). Reduce sodium intake and manage stress.",
            })

        tot_chol = norm["totChol"]
        if tot_chol > 240:
            recommendations.append({
                "title": "Cholesterol Control",
                "description": f"Your total cholesterol is {int(tot_chol)} mg/dL (high). Discuss lipid management and reduce saturated fats.",
            })
        elif tot_chol > 200:
            recommendations.append({
                "title": "Improve Cholesterol Levels",
                "description": f"Your total cholesterol is {int(tot_chol)} mg/dL. Increase fiber intake and reduce processed foods.",
            })

        if norm["diabetes"] == 1:
            recommendations.append({
                "title": "Diabetes Management",
                "description": "Maintain strict glycemic control. Regular exercise and medication adherence are critical for reducing CVD risk.",
            })

        if norm["prevalentHyp"] == 1:
            recommendations.append({
                "title": "Hypertension Control",
                "description": "Continue antihypertensive medication as prescribed and monitor BP regularly at home.",
            })

        recommendations.append({
            "title": "Regular Exercise",
            "description": "Aim for 150 minutes of moderate-intensity cardiovascular exercise per week (e.g., brisk walking, cycling, swimming).",
        })
        recommendations.append({
            "title": "Heart-Healthy Diet",
            "description": "Follow a Mediterranean or DASH diet. Increase fruits, vegetables, whole grains, and lean proteins. Limit salt and sugar.",
        })
        recommendations.append({
            "title": "Regular Check-ups",
            "description": "Schedule annual health check-ups and blood pressure monitoring to track your cardiovascular health.",
        })

        return recommendations[:5]

    def get_recommendations(self, health_data, risk_category):
        """Legacy string-list recommendation helper."""
        norm = self.normalize_input(health_data)
        prob_map = {"high": 0.6, "medium": 0.4, "low": 0.1}
        prob = prob_map.get(risk_category, 0.1)
        return [f"{r['title']}: {r['description']}" for r in self.get_detailed_recommendations(prob, norm)]

    def analyze_risk_factors(self, norm):
        """Categorize primary (high) and moderate risk factors matching app.py."""
        high_risk = []
        moderate_risk = []

        if norm["currentSmoker"] == 1:
            high_risk.append("Current Smoker")
        if norm["diabetes"] == 1:
            high_risk.append("Diabetes")
        if norm["BMI"] > 30:
            high_risk.append("Obesity (BMI > 30)")
        if norm["sysBP"] > 160:
            high_risk.append("Stage 2 Hypertension (SysBP > 160)")
        if norm["totChol"] > 240:
            high_risk.append("High Cholesterol (> 240)")

        if norm["age"] > 60 and norm["male"] == 1:
            moderate_risk.append("Age > 60 (Male)")
        elif norm["age"] > 65 and norm["male"] == 0:
            moderate_risk.append("Age > 65 (Female)")

        if norm["BMI"] > 25:
            moderate_risk.append("Overweight (BMI > 25)")
        if norm["sysBP"] > 130:
            moderate_risk.append("Elevated Blood Pressure")
        if norm["totChol"] > 200:
            moderate_risk.append("Elevated Cholesterol")
        if norm["prevalentHyp"] == 1:
            moderate_risk.append("History of Hypertension")

        return {
            "high": high_risk if high_risk else ["None identified"],
            "moderate": moderate_risk if moderate_risk else ["None identified"],
        }

    def explain_risk_drivers(self, norm, actual_prob):
        """Estimate each clinical factor's percentage-point contribution via batched sensitivity analysis."""
        if self.model is None or self.scaler is None:
            return []

        probes = [
            (
                "bp",
                "Blood Pressure",
                f"{int(norm['sysBP'])}/{int(norm['diaBP'])} mmHg",
                "118/76 mmHg",
                {"sysBP": 118.0, "diaBP": 76.0, "prevalentHyp": 0},
            ),
            (
                "smoking",
                "Smoking Habit",
                f"{int(norm['cigsPerDay'])} cigs/day" if norm["currentSmoker"] else "Non-smoker",
                "Non-smoker",
                {"currentSmoker": 0, "cigsPerDay": 0.0},
            ),
            (
                "cholesterol",
                "Total Cholesterol",
                f"{int(norm['totChol'])} mg/dL",
                "180 mg/dL",
                {"totChol": 180.0},
            ),
            (
                "bmi",
                "Body Mass Index",
                f"{norm['BMI']:.1f} kg/m2",
                "22.5 kg/m2",
                {"BMI": 22.5},
            ),
            (
                "glucose",
                "Fasting Glucose",
                f"{int(norm['glucose'])} mg/dL",
                "85 mg/dL",
                {"glucose": 85.0},
            ),
            (
                "diabetes",
                "Diabetes History",
                "Yes" if norm["diabetes"] else "No",
                "No",
                {"diabetes": 0},
            ),
            (
                "heartRate",
                "Resting Heart Rate",
                f"{int(norm['heartRate'])} bpm",
                "70 bpm",
                {"heartRate": 70.0},
            ),
            (
                "age",
                "Age Baseline",
                f"{int(norm['age'])} yrs",
                "40 yrs",
                {"age": 40.0},
            ),
        ]

        batch_rows = []
        for _, _, _, _, overrides in probes:
            modified = dict(norm)
            modified.update(overrides)
            batch_rows.append([modified[name] for name in FEATURE_NAMES])

        try:
            batch_np = np.array(batch_rows, dtype=float)
            scaled = self.scaler.transform(batch_np)
            reshaped = np.expand_dims(scaled, axis=2)
            probs = self.model.predict(reshaped, verbose=0).reshape(-1)
        except Exception:
            return []

        drivers = []
        for (key, label, current_disp, target_disp, _), cf_prob in zip(probes, probs):
            impact_pct = round((actual_prob - float(cf_prob)) * 100, 2)
            direction = "increases" if impact_pct > 0.4 else ("protective" if impact_pct < -0.4 else "neutral")
            drivers.append({
                "key": key,
                "label": label,
                "current_display": current_disp,
                "target_display": target_disp,
                "impact_pct": impact_pct,
                "direction": direction,
            })

        drivers.sort(key=lambda d: abs(d["impact_pct"]), reverse=True)
        return drivers

    def estimate_heart_age(self, norm, actual_prob):
        """Estimate vascular/heart age by matching actual risk against a healthy-vitals age curve."""
        actual_age = int(round(norm["age"]))
        if self.model is None or self.scaler is None:
            return {"heart_age": actual_age, "actual_age": actual_age, "delta_years": 0}

        ages = list(range(20, 86, 5))
        healthy_template = {
            "male": norm["male"],
            "education": norm["education"],
            "currentSmoker": 0,
            "cigsPerDay": 0.0,
            "BPMeds": 0,
            "prevalentStroke": 0,
            "prevalentHyp": 0,
            "diabetes": 0,
            "totChol": 180.0,
            "sysBP": 118.0,
            "diaBP": 76.0,
            "BMI": 22.5,
            "heartRate": 70.0,
            "glucose": 85.0,
        }

        batch = []
        for a in ages:
            row = dict(healthy_template)
            row["age"] = float(a)
            batch.append([row[name] for name in FEATURE_NAMES])

        try:
            scaled = self.scaler.transform(np.array(batch, dtype=float))
            probs = self.model.predict(np.expand_dims(scaled, axis=2), verbose=0).reshape(-1)
        except Exception:
            return {"heart_age": actual_age, "actual_age": actual_age, "delta_years": 0}

        if actual_prob <= float(probs[0]):
            est = ages[0]
        elif actual_prob >= float(probs[-1]):
            est = min(90, ages[-1] + int(round((actual_prob - float(probs[-1])) * 20)))
        else:
            est = actual_age
            for i in range(len(ages) - 1):
                p0, p1 = float(probs[i]), float(probs[i + 1])
                if (p0 <= actual_prob <= p1) or (p1 <= actual_prob <= p0):
                    span = abs(p1 - p0)
                    frac = abs(actual_prob - p0) / span if span > 1e-6 else 0.0
                    est = int(round(ages[i] + frac * (ages[i + 1] - ages[i])))
                    break

        est = max(18, min(95, est))
        return {
            "heart_age": est,
            "actual_age": actual_age,
            "delta_years": est - actual_age,
        }

    def compute_derived_vitals(self, norm):
        """Compute clinical pulse pressure and mean arterial pressure (MAP)."""
        sys_bp = float(norm["sysBP"])
        dia_bp = float(norm["diaBP"])
        pp = round(sys_bp - dia_bp, 1)
        mean_ap = round((sys_bp + 2.0 * dia_bp) / 3.0, 1)
        return {
            "pulse_pressure": pp,
            "pulse_pressure_status": "Elevated (arterial stiffness indicator)" if pp > 60 else ("Narrow" if pp < 25 else "Normal (40–60 mmHg)"),
            "map": mean_ap,
            "map_status": "High (> 100 mmHg)" if mean_ap > 100 else ("Low (< 70 mmHg)" if mean_ap < 70 else "Normal (70–100 mmHg)"),
        }

    def suggest_lab_tests(self, norm, risk_category):
        """Suggest practical clinical workup tests based on patient profile."""
        tests = ["Fasting Lipid Profile (LDL, HDL, Triglycerides)"]
        if norm["glucose"] >= 100 or norm["diabetes"] == 1:
            tests.append("HbA1c (3-Month Glycemic Average) & Fasting Glucose")
        if norm["sysBP"] >= 130 or norm["prevalentHyp"] == 1:
            tests.append("7-Day Home Blood Pressure Log & Serum Electrolytes / Creatinine")
        if risk_category in ("medium", "high") or norm["age"] >= 50:
            tests.append("12-Lead Resting Electrocardiogram (ECG)")
        if risk_category == "high" or norm["prevalentStroke"] == 1:
            tests.append("Echocardiogram & Cardiologist Preventive Evaluation")
        if norm["BMI"] >= 27:
            tests.append("Liver Function Panel & Sleep Apnea Screening (if fatigued)")
        return tests[:5]


def _extract_with_regex(user_text):
    """Deterministic fallback parser for voice/natural-language medical descriptions."""
    text = (user_text or "").lower()

    male = 0 if re.search(r"\b(female|woman|girl|lady)\b", text) else 1

    age_match = re.search(r"(?:age|aged)\s*(?:is|:)?\s*(\d{2,3})|\b(\d{2,3})\s*(?:years?\s*old|yrs|yo)\b", text)
    age = int(next(g for g in age_match.groups() if g is not None)) if age_match else 45

    edu_match = re.search(r"education\s*(?:level)?\s*(?:is|:)?\s*([1-4](?:\.\d)?)", text)
    education = float(edu_match.group(1)) if edu_match else 2.0

    cigs_match = re.search(r"(\d{1,3})\s*(?:cigarettes?|cigs?)(?:\s*(?:per|a|/)\s*day)?", text)
    cigs_per_day = int(cigs_match.group(1)) if cigs_match else 0
    non_smoker = bool(re.search(r"\b(non[- ]?smoker|don't smoke|do not smoke|never smoked|no smoking)\b", text))
    current_smoker = 0 if non_smoker else (1 if (cigs_per_day > 0 or re.search(r"\b(smoker|smokes|smoking)\b", text)) else 0)
    if current_smoker == 1 and cigs_per_day == 0:
        cigs_per_day = 10

    bp_meds = 1 if re.search(r"\b(bp meds|bp medication|blood pressure medication|hypertension medication)\b", text) else 0
    prevalent_stroke = 1 if re.search(r"\b(stroke|history of stroke)\b", text) and not re.search(r"\bno\s+stroke\b", text) else 0
    diabetes = 1 if re.search(r"\b(diabetes|diabetic)\b", text) and not re.search(r"\bno\s+diabetes\b", text) else 0

    bp_match = re.search(r"(?:bp|blood pressure)?\s*(?:is|of|:)?\s*(\d{2,3})\s*(?:over|/|by)\s*(\d{2,3})", text)
    if bp_match:
        sys_bp = float(bp_match.group(1))
        dia_bp = float(bp_match.group(2))
    else:
        sys_match = re.search(r"systolic\s*(?:bp)?\s*(?:is|:)?\s*(\d{2,3})", text)
        dia_match = re.search(r"diastolic\s*(?:bp)?\s*(?:is|:)?\s*(\d{2,3})", text)
        sys_bp = float(sys_match.group(1)) if sys_match else 120.0
        dia_bp = float(dia_match.group(1)) if dia_match else 80.0

    prevalent_hyp = 1 if (
        (re.search(r"\b(hypertension|high bp|high blood pressure)\b", text) and not re.search(r"\bno\s+hypertension\b", text))
        or sys_bp >= 140
    ) else 0

    chol_match = re.search(r"(?:total\s*)?(?:cholesterol|chol)\s*(?:is|of|:)?\s*(\d{2,3})", text)
    tot_chol = float(chol_match.group(1)) if chol_match else 200.0

    bmi_match = re.search(r"bmi\s*(?:is|of|:)?\s*(\d{2}(?:\.\d+)?)", text)
    bmi = float(bmi_match.group(1)) if bmi_match else 25.0

    hr_match = re.search(r"(?:heart rate|pulse|hr)\s*(?:is|of|:)?\s*(\d{2,3})", text)
    heart_rate = float(hr_match.group(1)) if hr_match else 75.0

    gluc_match = re.search(r"(?:glucose|blood sugar|sugar)\s*(?:is|of|:)?\s*(\d{2,3})", text)
    glucose = float(gluc_match.group(1)) if gluc_match else 85.0

    values = [
        male, age, education, current_smoker, cigs_per_day,
        bp_meds, prevalent_stroke, prevalent_hyp, diabetes,
        tot_chol, sys_bp, dia_bp, bmi, heart_rate, glucose,
    ]
    return values, dict(zip(FEATURE_NAMES, values))


def extract_features_from_text(user_text, api_key=None):
    """Extract 15 CVD prediction features using Gemini AI if configured, else smart regex parser."""
    key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if key and key != "your-api-key-here":
        try:
            import google.generativeai as genai

            genai.configure(api_key=key)
            ai_model = genai.GenerativeModel("gemini-1.5-flash")
            prompt = f"""
Analyze this medical data: "{user_text}".
Extract exactly 15 numerical features in this order for CVD prediction:
male(0/1), age, education(1-4), currentSmoker(0/1), cigsPerDay,
BPMeds(0/1), prevalentStroke(0/1), prevalentHyp(0/1), diabetes(0/1),
totChol, sysBP, diaBP, BMI, heartRate, glucose

Return ONLY a JSON array of 15 numbers. No explanation.
Example: [1, 50, 2, 0, 0, 0, 0, 1, 0, 200, 130, 80, 28.5, 75, 90]
"""
            response = ai_model.generate_content(prompt)
            raw = response.text.strip().replace("```json", "").replace("```python", "").replace("```", "").strip()
            parsed = json.loads(raw)
            if isinstance(parsed, list) and len(parsed) == 15:
                values = [float(v) for v in parsed]
                values[0] = 1 if values[0] > 0 else 0
                return {
                    "features": values,
                    "named_features": dict(zip(FEATURE_NAMES, values)),
                    "source": "gemini",
                }
        except Exception as e:
            print(f"Gemini extraction fallback triggered: {e}")

    values, named = _extract_with_regex(user_text)
    return {
        "features": values,
        "named_features": named,
        "source": "smart_parser",
    }


def extract_vitals_from_image(image_bytes, mime_type="image/png", api_key=None):
    """Extract lab-report vitals from an image using Gemini Vision when configured."""
    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not key or key == "your-api-key-here":
        return {
            "ocr_available": False,
            "extracted": {},
            "summary": "Automated lab-report OCR requires GEMINI_API_KEY in .env. Your image is attached; enter the lab numbers directly in the vitals table.",
        }

    try:
        import google.generativeai as genai

        genai.configure(api_key=key)
        vision_model = genai.GenerativeModel("gemini-1.5-flash")
        prompt = """
Inspect this medical lab report or vitals screenshot.
Extract any visible clinical numbers into a JSON object using ONLY these keys when found:
age (number), male (1 for male, 0 for female), sysBP (number), diaBP (number),
totChol (number mg/dL), glucose (number mg/dL), BMI (number), heartRate (number bpm),
diabetes (0 or 1), prevalentHyp (0 or 1).
Also include a short string key "notes" summarizing what was read.
Return ONLY valid JSON.
"""
        response = vision_model.generate_content([
            prompt,
            {"mime_type": mime_type or "image/png", "data": image_bytes},
        ])
        raw = response.text.strip().replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        notes = parsed.pop("notes", "Extracted values from uploaded medical image.")
        return {
            "ocr_available": True,
            "extracted": parsed,
            "summary": notes,
        }
    except Exception as e:
        return {
            "ocr_available": False,
            "extracted": {},
            "summary": f"Vision extraction could not read the image ({e}). Please enter values manually.",
        }


def answer_heart_assistant(question, context=None, api_key=None):
    """Answer user questions grounded in their latest CVD assessment."""
    question_clean = (question or "").strip()
    if not question_clean:
        return {"answer": "Please enter a question about your cardiovascular screening or vitals.", "source": "system"}

    ctx = context or {}
    pct = ctx.get("risk_percentage")
    cat = ctx.get("risk_category", "unknown")
    feats = ctx.get("normalized_features") or {}

    key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if key and key != "your-api-key-here":
        try:
            import google.generativeai as genai

            genai.configure(api_key=key)
            ai_model = genai.GenerativeModel("gemini-1.5-flash")
            prompt = f"""
You are CardioGuard AI, a calm, clear educational cardiovascular health assistant.
Patient context:
- 10-year CHD risk estimate: {pct}% ({cat} risk)
- Vitals: {json.dumps(feats)}

User question: "{question_clean}"

Provide a concise, practical, evidence-based educational answer tailored to their numbers.
Always include a brief reminder to confirm medical decisions with a qualified doctor.
"""
            response = ai_model.generate_content(prompt)
            return {"answer": response.text.strip(), "source": "gemini"}
        except Exception as e:
            print(f"Assistant fallback triggered: {e}")

    # Clinical rule-based tailored response
    parts = []
    if pct is not None:
        parts.append(
            f"Based on your current screening, your 10-year CHD risk estimate is {float(pct):.1f}% ({str(cat).upper()} risk)."
        )

    q_low = question_clean.lower()
    sys_bp = feats.get("sysBP")
    chol = feats.get("totChol")
    bmi = feats.get("BMI")
    gluc = feats.get("glucose")
    smoker = feats.get("currentSmoker")

    if any(w in q_low for w in ["diet", "food", "eat", "cholesterol", "chol"]):
        chol_note = f" (yours is {int(chol)} mg/dL vs target <200 mg/dL)" if chol else ""
        parts.append(
            f"For cholesterol and arterial health{chol_note}, prioritize soluble fiber (oats, beans, apples, flaxseed), fatty fish/omega-3s, olive oil, and leafy greens while cutting trans fats, deep-fried foods, and processed meats (DASH / Mediterranean pattern)."
        )
    elif any(w in q_low for w in ["bp", "blood pressure", "hypertension", "salt", "sodium"]):
        bp_note = f" (yours is {int(sys_bp)} mmHg vs target <130 mmHg)" if sys_bp else ""
        parts.append(
            f"To support healthy blood pressure{bp_note}, keep sodium under 2,300 mg/day (ideally ~1,500 mg), include potassium-rich whole foods (spinach, bananas, lentils), get 150 min/week of brisk walking, and monitor readings twice daily."
        )
    elif any(w in q_low for w in ["doctor", "ask", "test", "appointment", "hospital"]):
        parts.append(
            "Useful questions for your physician: (1) Should we confirm my lipid panel (LDL/HDL/triglycerides) and HbA1c? (2) What blood pressure target is safest for me? (3) Would lifestyle changes alone suffice for 3 months or is preventive medication appropriate?"
        )
    elif any(w in q_low for w in ["lower", "reduce", "improve", "what if", "smoke", "exercise", "weight", "bmi"]):
        tips = []
        if smoker == 1:
            tips.append("stopping smoking delivers the largest single drop in 10-year CHD risk")
        if sys_bp and float(sys_bp) > 130:
            tips.append(f"lowering systolic BP from {int(sys_bp)} toward <130 mmHg")
        if chol and float(chol) > 200:
            tips.append(f"bringing total cholesterol from {int(chol)} toward <200 mg/dL")
        if bmi and float(bmi) > 25:
            tips.append(f"gradually moving BMI from {float(bmi):.1f} toward 18.5-24.9")
        if gluc and float(gluc) > 100:
            tips.append(f"monitoring fasting glucose ({int(gluc)} mg/dL)")
        focus = "; ".join(tips) if tips else "maintaining 150 min/week aerobic activity, 7-9 hrs sleep, and annual checkups"
        parts.append(f"Highest-impact steps for your profile: {focus}. Try the What-If Prevention Lab sliders to preview how each change lowers your model score.")
    else:
        parts.append(
            "You can test lifestyle improvements in the What-If Prevention Lab, review your Top Risk Drivers chart to see which measurements had the largest effect, and bring the exported PDF summary to your doctor."
        )

    parts.append("Note: This is educational guidance only — please confirm all medical decisions with a qualified physician.")
    return {"answer": "\n\n".join(parts), "source": "clinical_guide"}
