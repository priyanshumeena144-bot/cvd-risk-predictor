# ❤️ Cardiovascular Risk Predictor & Symptom Checker

An interactive healthcare web application built using Streamlit and Machine Learning for educational health screening and cardiovascular disease risk prediction.

The platform allows users to:
- Check symptoms and possible health conditions
- Predict cardiovascular disease (CVD) risk
- Receive health guidance and consultation recommendations
- Explore health analytics through an interactive dashboard

---

# 🌐 Live Demo

https://cvd-risk-predictor-2jc9.onrender.com

---

# 📌 Features

## 🩺 Symptom Checker
- Enter symptoms in natural language
- Get possible disease suggestions
- Receive doctor consultation recommendations
- Emergency alerts for serious symptoms such as:
  - Chest pain
  - Shortness of breath
  - Severe dizziness
  - Sweating with discomfort

---

## ❤️ Cardiovascular Risk Prediction
- Manual health parameter input
- Machine Learning-based CVD risk assessment
- Real-time prediction results
- Risk insights and preventive recommendations

---

## 📊 Health Dashboard
- Interactive health analytics
- Health improvement tips
- Lifestyle recommendations
- Trusted healthcare resources

---

## 🎤 Optional Voice Input
Voice-based symptom extraction is supported when Gemini API configuration is enabled.

---

# ⚠️ Important Disclaimer

This project is developed for educational and research purposes only.

The application does not provide a confirmed medical diagnosis and should not replace professional medical advice, diagnosis, or treatment. Users should always consult a qualified healthcare professional before making medical decisions.

---

# 🧠 Workflow

```text
User Input
   ↓
Data Preprocessing
   ↓
Machine Learning Prediction
   ↓
Risk Analysis
   ↓
Interactive Result Dashboard
```

---

# 🛠️ Tech Stack

## Frontend
- Streamlit
- HTML
- CSS

## Backend
- Python

## Machine Learning
- TensorFlow / Keras
- Scikit-learn
- NumPy
- Pandas
- Joblib

## Deployment
- Docker
- Render
- GitHub

## Optional AI Integration
- Google Gemini API

---

# 📂 Project Structure

```text
cvd-risk-predictor/
│
├── app.py
├── requirements.txt
├── Dockerfile
├── README.md
├── my_cnn_lstm_model.keras
├── my_scaler.joblib
├── .streamlit/
├── assets/
└── static/
```

---

# 🚀 Run Locally

## 1. Clone Repository

```bash
git clone https://github.com/priyanshumeena144-bot/cvd-risk-predictor.git
```

---

## 2. Navigate to Project Folder

```bash
cd cvd-risk-predictor
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Run Application

```bash
streamlit run app.py
```

---

## 5. Open in Browser

```text
http://127.0.0.1:8501
```

---

# 🐳 Docker Deployment

## Build Docker Image

```bash
docker build -t cvd-risk-predictor .
```

---

## Run Docker Container

```bash
docker run -p 8501:8501 cvd-risk-predictor
```

---

# ☁️ Deployment

The application is successfully deployed on Render.

## Live Website

https://cvd-risk-predictor-2jc9.onrender.com

---

# 🔑 Optional Gemini API Setup

The application works without Gemini integration.

For voice-based AI extraction, add the following secret:

## `.streamlit/secrets.toml`

```toml
GEMINI_API_KEY = "your_api_key_here"
```

Without this key, the Symptom Checker and CVD Prediction modules still function normally.

---

# 🧪 Example Symptoms

Try inputs such as:

```text
fever, cough, headache, body pain
```

or

```text
chest pain, shortness of breath, sweating
```

The system will provide:
- Possible condition suggestions
- Health guidance
- Consultation recommendations

---

# 📸 Screenshots

## Homepage
Add homepage screenshot here.

## Symptom Checker
Add symptom checker screenshot here.

## Risk Prediction Dashboard
Add dashboard screenshot here.

## Prediction Result
Add prediction result screenshot here.

---

# 📈 Future Improvements

- User authentication
- PDF health report generation
- Multi-disease prediction
- Improved AI chatbot assistance
- Mobile optimization
- Advanced analytics dashboard

---

# 👨‍💻 Developer

## Priyanshu Meena

Software Engineering Student  
Delhi Technological University (DTU)

GitHub:
https://github.com/priyanshumeena144-bot

---

# ⭐ Support

If you found this project useful:

- Star the repository
- Share feedback
- Connect on LinkedIn

---

# 🔗 GitHub Repository

https://github.com/priyanshumeena144-bot/cvd-risk-predictor
