SYMPTOM_RULES = [
    {
        "disease": "Common cold or upper respiratory infection",
        "symptoms": {"runny nose", "sneezing", "sore throat", "cough", "mild fever", "headache"},
        "doctor": "Consult a doctor if symptoms last more than 3 days, fever is high, breathing becomes difficult, or you have existing health problems.",
        "care": "Rest, drink fluids, use steam inhalation, and avoid close contact with others.",
    },
    {
        "disease": "Influenza or viral fever",
        "symptoms": {"fever", "body pain", "fatigue", "cough", "headache", "chills"},
        "doctor": "Consult a doctor, especially if fever is high, symptoms are severe, or the patient is elderly, pregnant, diabetic, or has heart/lung disease.",
        "care": "Rest, hydrate well, monitor temperature, and avoid self-medicating with antibiotics.",
    },
    {
        "disease": "Possible dengue or mosquito-borne fever",
        "symptoms": {"high fever", "severe headache", "joint pain", "rash", "vomiting", "bleeding gums"},
        "doctor": "Visit a doctor urgently for blood tests and proper monitoring.",
        "care": "Drink fluids and avoid aspirin or ibuprofen unless a doctor advises it.",
    },
    {
        "disease": "Possible stomach infection or food poisoning",
        "symptoms": {"vomiting", "diarrhea", "stomach pain", "nausea", "fever", "weakness"},
        "doctor": "Consult a doctor if there is dehydration, blood in stool, persistent vomiting, severe pain, or symptoms last more than 24 hours.",
        "care": "Take oral rehydration solution, eat light food, and avoid oily or spicy meals.",
    },
    {
        "disease": "Possible migraine or tension headache",
        "symptoms": {"headache", "nausea", "sensitivity to light", "dizziness", "blurred vision"},
        "doctor": "Consult a doctor if headache is sudden, severe, repeated, or comes with weakness, fainting, confusion, or vision changes.",
        "care": "Rest in a quiet room, hydrate, reduce screen time, and track headache triggers.",
    },
    {
        "disease": "Possible diabetes-related symptoms",
        "symptoms": {"excessive thirst", "frequent urination", "fatigue", "blurred vision", "weight loss", "slow wound healing"},
        "doctor": "Book a doctor consultation and ask about blood sugar testing.",
        "care": "Avoid sugary drinks and monitor symptoms until evaluated.",
    },
    {
        "disease": "Possible urinary tract infection",
        "symptoms": {"burning urination", "frequent urination", "lower abdominal pain", "fever", "back pain"},
        "doctor": "Consult a doctor because UTIs may need urine testing and medicines.",
        "care": "Drink water and do not delay care if fever or back pain is present.",
    },
    {
        "disease": "Possible heart-related emergency",
        "symptoms": {"chest pain", "shortness of breath", "left arm pain", "sweating", "dizziness", "palpitations"},
        "doctor": "Seek emergency medical help immediately. Do not wait for an online prediction.",
        "care": "Stop physical activity, sit down, and call local emergency services or go to the nearest emergency department.",
    },
]

EMERGENCY_SYMPTOMS = {
    "chest pain",
    "shortness of breath",
    "left arm pain",
    "fainting",
    "confusion",
    "severe bleeding",
    "severe allergic reaction",
    "difficulty speaking",
    "face drooping",
}

SYMPTOM_OPTIONS = sorted({
    symptom
    for rule in SYMPTOM_RULES
    for symptom in rule["symptoms"]
}.union(EMERGENCY_SYMPTOMS))


def predict_from_symptoms(selected_symptoms, free_text=""):
    """Return detected symptoms, top 3 possible disease matches, and emergency status."""
    normalized_text = (free_text or "").lower()
    symptoms = {s.lower().strip() for s in (selected_symptoms or []) if s}
    symptoms.update(symptom for symptom in SYMPTOM_OPTIONS if symptom in normalized_text)

    matches = []
    for rule in SYMPTOM_RULES:
        matched = symptoms.intersection(rule["symptoms"])
        if matched:
            score = len(matched) / len(rule["symptoms"])
            matches.append({
                "disease": rule["disease"],
                "matched": sorted(matched),
                "score": score,
                "confidence": min(round(score * 100), 100),
                "doctor": rule["doctor"],
                "care": rule["care"],
            })

    matches.sort(key=lambda item: (item["score"], len(item["matched"])), reverse=True)
    emergency = bool(symptoms.intersection(EMERGENCY_SYMPTOMS))
    return sorted(symptoms), matches[:3], emergency
