from flask import Blueprint, request, jsonify
from backend.utils.symptoms import SYMPTOM_OPTIONS, EMERGENCY_SYMPTOMS, predict_from_symptoms

symptoms_bp = Blueprint('symptoms', __name__, url_prefix='/api/symptoms')


@symptoms_bp.route('/options', methods=['GET'])
def get_symptom_options():
    """Return available symptom options and emergency symptoms."""
    return jsonify({
        'symptoms': SYMPTOM_OPTIONS,
        'emergency_symptoms': sorted(EMERGENCY_SYMPTOMS),
    }), 200


@symptoms_bp.route('/check', methods=['POST'])
def check_symptoms():
    """Evaluate selected and free-text symptoms and return top 3 possible conditions."""
    data = request.get_json() or {}
    selected = data.get('selected_symptoms') or []
    free_text = data.get('free_text') or ''

    detected, matches, emergency = predict_from_symptoms(selected, free_text)

    return jsonify({
        'detected_symptoms': detected,
        'matches': matches,
        'emergency': emergency,
        'disclaimer': 'This tool gives possible health conditions based on symptoms. It is not a confirmed diagnosis. Please consult a qualified doctor for proper medical advice.',
    }), 200
