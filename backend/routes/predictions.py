import base64
from flask import Blueprint, request, jsonify, current_app
from backend.models.user import db, User, HealthPrediction
from backend.utils.auth import token_required, verify_token
from backend.utils.prediction import (
    PredictionEngine,
    extract_features_from_text,
    extract_vitals_from_image,
    answer_heart_assistant,
)

prediction_bp = Blueprint('predictions', __name__, url_prefix='/api/predictions')
prediction_engine = PredictionEngine()


def _get_optional_user():
    """Return authenticated User if a valid Bearer token is provided, else None."""
    auth_header = request.headers.get('Authorization', '')
    if not auth_header.startswith('Bearer '):
        return None
    token = auth_header.split(' ', 1)[1].strip()
    if not token or token in {'null', 'undefined'}:
        return None
    payload = verify_token(token)
    if not payload:
        return None
    user = User.query.get(payload.get('user_id'))
    return user if (user and user.is_active) else None


@prediction_bp.route('/predict', methods=['POST'])
def make_prediction():
    """Make a CVD risk prediction (persists to DB when signed in)."""
    data = request.get_json() or {}

    required_fields = ['age', 'cholesterol', 'bmi', 'glucose']
    has_sys = any(k in data and data[k] not in (None, '') for k in ('sysBP', 'systolic_bp'))
    has_dia = any(k in data and data[k] not in (None, '') for k in ('diaBP', 'diastolic_bp'))
    has_hr = any(k in data and data[k] not in (None, '') for k in ('heartRate', 'heart_rate'))
    has_chol = any(k in data and data[k] not in (None, '') for k in ('totChol', 'cholesterol'))
    has_bmi = any(k in data and data[k] not in (None, '') for k in ('BMI', 'bmi'))

    if not all([data.get('age') not in (None, ''), has_sys, has_dia, has_chol, has_bmi, has_hr, data.get('glucose') not in (None, '')]):
        return jsonify({'message': 'Missing required health metrics'}), 400

    norm_preview = prediction_engine.normalize_input(data)
    if norm_preview['sysBP'] <= norm_preview['diaBP']:
        return jsonify({'message': 'Systolic BP must be greater than Diastolic BP (e.g. 120/80)'}), 400

    prediction_result = prediction_engine.predict(data)
    if prediction_result.get('error'):
        return jsonify({'message': prediction_result['error']}), 500

    norm = prediction_result['normalized_features']
    recommendations = prediction_result['recommendations']
    detailed_recommendations = prediction_result['detailed_recommendations']
    risk_factors = prediction_result['risk_factors']

    current_user = _get_optional_user()
    saved_id = None
    created_at = None

    if current_user is not None:
        health_prediction = HealthPrediction(
            user_id=current_user.id,
            age=int(norm['age']),
            gender='M' if norm['male'] == 1 else 'F',
            cigarettes_per_day=norm['cigsPerDay'],
            systolic_bp=norm['sysBP'],
            diastolic_bp=norm['diaBP'],
            cholesterol=norm['totChol'],
            bmi=norm['BMI'],
            glucose=norm['glucose'],
            heart_rate=int(norm['heartRate']),
            stroke=bool(norm['prevalentStroke']),
            hypertension=bool(norm['prevalentHyp']),
            diabetes=bool(norm['diabetes']),
            current_smoker=bool(norm['currentSmoker']),
            prevalent_stroke=bool(norm['prevalentStroke']),
            prevalent_hyp=bool(norm['prevalentHyp']),
            education=str(norm['education']),
            risk_score=prediction_result['risk_score'],
            risk_percentage=prediction_result['risk_percentage'],
            risk_category=prediction_result['risk_category'],
            recommendations='\n'.join(recommendations),
            notes=data.get('notes', '')
        )
        try:
            db.session.add(health_prediction)
            db.session.commit()
            saved_id = health_prediction.id
            created_at = health_prediction.created_at.isoformat()
        except Exception as e:
            db.session.rollback()
            return jsonify({'message': f'Error saving prediction: {str(e)}'}), 500

    payload = {
        'id': saved_id,
        'risk_score': prediction_result['risk_score'],
        'risk_percentage': prediction_result['risk_percentage'],
        'risk_category': prediction_result['risk_category'],
        'recommendations': recommendations,
        'detailed_recommendations': detailed_recommendations,
        'risk_factors': risk_factors,
        'risk_drivers': prediction_result.get('risk_drivers', []),
        'heart_age': prediction_result.get('heart_age'),
        'derived_vitals': prediction_result.get('derived_vitals'),
        'suggested_labs': prediction_result.get('suggested_labs', []),
        'normalized_features': norm,
        'created_at': created_at,
    }

    return jsonify({
        'message': 'Prediction made successfully',
        'risk_score': payload['risk_percentage'],
        'risk_probability': payload['risk_score'],
        'risk_category': payload['risk_category'],
        'recommendations': recommendations,
        'detailed_recommendations': detailed_recommendations,
        'risk_factors': risk_factors,
        'risk_drivers': payload['risk_drivers'],
        'heart_age': payload['heart_age'],
        'derived_vitals': payload['derived_vitals'],
        'suggested_labs': payload['suggested_labs'],
        'normalized_features': norm,
        'prediction': payload,
    }), 201 if saved_id else 200


@prediction_bp.route('/extract-voice', methods=['POST'])
def extract_voice():
    """Extract 15 CVD features from voice transcript or natural language text."""
    data = request.get_json() or {}
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'message': 'Please provide voice or text input'}), 400

    api_key = current_app.config.get('GEMINI_API_KEY') or None
    extracted = extract_features_from_text(text, api_key=api_key)

    result = {
        'text': text,
        'features': extracted['features'],
        'named_features': extracted['named_features'],
        'source': extracted['source'],
    }

    if data.get('predict', True):
        pred = prediction_engine.predict(extracted['named_features'])
        if pred.get('error'):
            return jsonify({'message': pred['error']}), 500
        result['prediction'] = {
            'risk_score': pred['risk_score'],
            'risk_percentage': pred['risk_percentage'],
            'risk_category': pred['risk_category'],
            'recommendations': pred['recommendations'],
            'detailed_recommendations': pred['detailed_recommendations'],
            'risk_factors': pred['risk_factors'],
            'risk_drivers': pred.get('risk_drivers', []),
            'heart_age': pred.get('heart_age'),
            'derived_vitals': pred.get('derived_vitals'),
            'suggested_labs': pred.get('suggested_labs', []),
            'normalized_features': pred['normalized_features'],
        }

    return jsonify(result), 200


@prediction_bp.route('/simulate', methods=['POST'])
def simulate_prediction():
    """Lightweight what-if simulation without writing to database."""
    data = request.get_json() or {}
    pred = prediction_engine.predict(data)
    if pred.get('error'):
        return jsonify({'message': pred['error']}), 500
    return jsonify({
        'risk_score': pred['risk_score'],
        'risk_percentage': pred['risk_percentage'],
        'risk_category': pred['risk_category'],
        'risk_drivers': pred.get('risk_drivers', []),
        'heart_age': pred.get('heart_age'),
        'derived_vitals': pred.get('derived_vitals'),
        'detailed_recommendations': pred['detailed_recommendations'],
        'normalized_features': pred['normalized_features'],
    }), 200


@prediction_bp.route('/extract-image', methods=['POST'])
def extract_image():
    """Extract vitals from a captured or uploaded lab report image."""
    image_bytes = None
    mime_type = 'image/png'

    if 'image' in request.files:
        f = request.files['image']
        image_bytes = f.read()
        mime_type = f.mimetype or 'image/png'
    else:
        data = request.get_json(silent=True) or {}
        raw_b64 = data.get('image_data', '')
        if raw_b64.startswith('data:'):
            header, b64_body = raw_b64.split(',', 1)
            if ';' in header:
                mime_type = header.split(':', 1)[1].split(';', 1)[0]
            image_bytes = base64.b64decode(b64_body)

    if not image_bytes:
        return jsonify({'message': 'No image provided'}), 400

    api_key = current_app.config.get('GEMINI_API_KEY') or None
    res = extract_vitals_from_image(image_bytes, mime_type=mime_type, api_key=api_key)
    return jsonify(res), 200


@prediction_bp.route('/ask-assistant', methods=['POST'])
def ask_assistant():
    """Contextual AI Heart Health Q&A endpoint."""
    data = request.get_json() or {}
    question = data.get('question', '')
    context = data.get('context') or {}
    api_key = current_app.config.get('GEMINI_API_KEY') or None
    res = answer_heart_assistant(question, context=context, api_key=api_key)
    return jsonify(res), 200


@prediction_bp.route('/latest', methods=['GET'])
@token_required
def get_latest_prediction(current_user):
    """Get user's most recent prediction for the dashboard."""
    latest = HealthPrediction.query.filter_by(user_id=current_user.id)\
        .order_by(HealthPrediction.created_at.desc())\
        .first()

    if not latest:
        return jsonify({'prediction': None}), 200

    recs = [line for line in (latest.recommendations or '').split('\n') if line.strip()]
    return jsonify({
        'id': latest.id,
        'risk_score': latest.risk_percentage,
        'risk_probability': latest.risk_score,
        'risk_category': latest.risk_category,
        'recommendations': recs,
        'created_at': latest.created_at.isoformat(),
        'health_metrics': {
            'blood_pressure': f"{int(latest.systolic_bp)}/{int(latest.diastolic_bp)} mmHg",
            'cholesterol': f"{int(latest.cholesterol)} mg/dL",
            'bmi': f"{latest.bmi:.1f}",
            'heart_rate': f"{latest.heart_rate} bpm",
        }
    }), 200


@prediction_bp.route('/history', methods=['GET'])
@token_required
def get_prediction_history(current_user):
    """Get user's prediction history"""
    limit = request.args.get('limit', 10, type=int)
    offset = request.args.get('offset', 0, type=int)

    predictions = HealthPrediction.query.filter_by(user_id=current_user.id)\
        .order_by(HealthPrediction.created_at.desc())\
        .limit(limit)\
        .offset(offset)\
        .all()

    total = HealthPrediction.query.filter_by(user_id=current_user.id).count()

    return jsonify({
        'predictions': [p.to_dict() for p in predictions],
        'total': total,
        'limit': limit,
        'offset': offset
    }), 200


@prediction_bp.route('/<int:prediction_id>', methods=['GET'])
@token_required
def get_prediction(current_user, prediction_id):
    """Get a specific prediction"""
    prediction = HealthPrediction.query.filter_by(
        id=prediction_id,
        user_id=current_user.id
    ).first()

    if not prediction:
        return jsonify({'message': 'Prediction not found'}), 404

    return jsonify(prediction.to_dict()), 200


@prediction_bp.route('/<int:prediction_id>', methods=['DELETE'])
@token_required
def delete_prediction(current_user, prediction_id):
    """Delete a prediction"""
    prediction = HealthPrediction.query.filter_by(
        id=prediction_id,
        user_id=current_user.id
    ).first()

    if not prediction:
        return jsonify({'message': 'Prediction not found'}), 404

    try:
        db.session.delete(prediction)
        db.session.commit()
        return jsonify({'message': 'Prediction deleted successfully'}), 200
    except Exception as e:
        db.session.rollback()
        return jsonify({'message': f'Error deleting prediction: {str(e)}'}), 500


@prediction_bp.route('/compare', methods=['POST'])
@token_required
def compare_predictions(current_user):
    """Compare multiple predictions"""
    data = request.get_json() or {}
    prediction_ids = data.get('prediction_ids', [])

    if len(prediction_ids) < 2:
        return jsonify({'message': 'At least 2 predictions required for comparison'}), 400

    predictions = HealthPrediction.query.filter(
        HealthPrediction.id.in_(prediction_ids),
        HealthPrediction.user_id == current_user.id
    ).all()

    if len(predictions) < 2:
        return jsonify({'message': 'Not enough valid predictions found'}), 404

    sorted_preds = sorted(predictions, key=lambda x: x.created_at)
    risk_trend = [{'date': p.created_at.isoformat(), 'percentage': p.risk_percentage} for p in sorted_preds]

    return jsonify({
        'predictions': [p.to_dict() for p in predictions],
        'risk_trend': risk_trend,
        'improvement': sorted_preds[-1].risk_percentage - sorted_preds[0].risk_percentage
    }), 200
