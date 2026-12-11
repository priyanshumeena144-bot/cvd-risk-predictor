from flask import Blueprint, request, jsonify, send_file
from backend.models.user import HealthPrediction
from backend.utils.auth import token_required
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.graphics.barcode import qr
from reportlab.graphics.shapes import Drawing
from reportlab.lib.units import inch
from reportlab.lib import colors
from datetime import datetime
import csv
import io

export_bp = Blueprint('export', __name__, url_prefix='/api/export')


def _build_pdf_report(
    patient_name,
    risk_category,
    risk_percentage,
    metrics_rows,
    history_rows,
    recommendations,
    heart_age=None,
    derived_vitals=None,
    risk_drivers=None,
    suggested_labs=None,
):
    pdf_buffer = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buffer, pagesize=letter)
    elements = []
    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=21,
        textColor=colors.HexColor('#e11d48'),
        spaceAfter=18,
        alignment=1
    )
    elements.append(Paragraph("CardioGuard AI — Clinical Risk Summary", title_style))

    info_style = ParagraphStyle('Info', parent=styles['Normal'], fontSize=10)
    elements.append(Paragraph(f"<b>Report Date:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}", info_style))
    elements.append(Paragraph(f"<b>Patient:</b> {patient_name}", info_style))
    elements.append(Spacer(1, 0.2 * inch))

    risk_color = {
        'low': '#16a34a',
        'medium': '#d97706',
        'high': '#dc2626'
    }.get((risk_category or 'low').lower(), '#2563eb')

    summary_style = ParagraphStyle(
        'Summary',
        parent=styles['Heading2'],
        fontSize=14,
        textColor=colors.HexColor(risk_color),
        spaceAfter=8
    )
    elements.append(Paragraph(f"Risk Level: {(risk_category or 'unknown').upper()} | 10-Year CHD Risk: {risk_percentage}%", summary_style))

    if heart_age:
        elements.append(Paragraph(
            f"<b>Estimated Heart Age:</b> {heart_age.get('heart_age')} yrs (Actual Age: {heart_age.get('actual_age')} yrs)",
            info_style
        ))
    if derived_vitals:
        elements.append(Paragraph(
            f"<b>Pulse Pressure:</b> {derived_vitals.get('pulse_pressure')} mmHg ({derived_vitals.get('pulse_pressure_status')}) | "
            f"<b>MAP:</b> {derived_vitals.get('map')} mmHg",
            info_style
        ))
    elements.append(Spacer(1, 0.18 * inch))

    table_style = TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1e293b')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#f8fafc')),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
    ])

    elements.append(Paragraph("Measured Health Metrics", styles['Heading3']))
    metrics_table = Table(metrics_rows)
    metrics_table.setStyle(table_style)
    elements.append(metrics_table)
    elements.append(Spacer(1, 0.2 * inch))

    elements.append(Paragraph("Medical History", styles['Heading3']))
    history_table = Table(history_rows)
    history_table.setStyle(table_style)
    elements.append(history_table)
    elements.append(Spacer(1, 0.2 * inch))

    if risk_drivers:
        elements.append(Paragraph("Top Explainable AI Risk Drivers", styles['Heading3']))
        driver_rows = [['Clinical Factor', 'Current', 'Healthy Target', 'Impact']]
        for d in risk_drivers[:5]:
            sign = '+' if float(d.get('impact_pct', 0)) > 0 else ''
            driver_rows.append([
                str(d.get('label', '')),
                str(d.get('current_display', '')),
                str(d.get('target_display', '')),
                f"{sign}{d.get('impact_pct', 0)}%"
            ])
        d_table = Table(driver_rows)
        d_table.setStyle(table_style)
        elements.append(d_table)
        elements.append(Spacer(1, 0.2 * inch))

    if suggested_labs:
        elements.append(Paragraph("Recommended Clinical Tests to Discuss", styles['Heading3']))
        for lab in suggested_labs:
            elements.append(Paragraph(f"• {lab}", styles['Normal']))
        elements.append(Spacer(1, 0.18 * inch))

    doctor_questions = [
        "Should I confirm a fasting lipid panel and HbA1c based on these numbers?",
        "What target blood pressure and cholesterol range is safest for my profile?",
        "Are lifestyle changes sufficient for the next 3 months, or is preventive medication advised?",
        "How often should I recheck my blood pressure and cardiovascular risk?",
    ]
    elements.append(Paragraph("Questions to Ask Your Doctor", styles['Heading3']))
    for q in doctor_questions:
        elements.append(Paragraph(f"• {q}", styles['Normal']))
    elements.append(Spacer(1, 0.18 * inch))

    if recommendations:
        elements.append(Paragraph("Personalized Recommendations", styles['Heading3']))
        for rec in recommendations:
            if rec.strip():
                elements.append(Paragraph(f"• {rec}", styles['Normal']))

    elements.append(Spacer(1, 0.22 * inch))
    qr_payload = (
        f"CardioGuard AI | Patient: {patient_name} | "
        f"10Y CHD Risk: {risk_percentage}% ({(risk_category or 'unknown').upper()}) | "
        f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
    )
    if heart_age:
        qr_payload += f" | Heart Age: {heart_age.get('heart_age')}y"
    qr_widget = qr.QrCodeWidget(qr_payload)
    bounds = qr_widget.getBounds()
    qr_size = 86
    w = bounds[2] - bounds[0]
    h = bounds[3] - bounds[1]
    qr_drawing = Drawing(qr_size, qr_size, transform=[qr_size / w, 0, 0, qr_size / h, 0, 0])
    qr_drawing.add(qr_widget)

    qr_row = Table([[
        qr_drawing,
        Paragraph(
            "<b>Scan Summary QR Code</b><br/>Encodes patient name, 10-year CHD risk score, heart age, and report timestamp for quick clinic review.",
            ParagraphStyle('QRInfo', parent=styles['Normal'], fontSize=9)
        )
    ]], colWidths=[1.3 * inch, 4.9 * inch])
    qr_row.setStyle(TableStyle([('VALIGN', (0, 0), (-1, -1), 'MIDDLE')]))
    elements.append(qr_row)

    elements.append(Spacer(1, 0.22 * inch))
    elements.append(Paragraph(
        "Disclaimer: This report is for educational screening purposes only. Please consult a qualified physician for medical decisions.",
        ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=8, textColor=colors.red)
    ))

    doc.build(elements)
    pdf_buffer.seek(0)
    return pdf_buffer


@export_bp.route('/pdf/<int:prediction_id>', methods=['GET'])
@token_required
def export_pdf(current_user, prediction_id):
    """Export saved prediction as PDF"""
    prediction = HealthPrediction.query.filter_by(
        id=prediction_id,
        user_id=current_user.id
    ).first()

    if not prediction:
        return jsonify({'message': 'Prediction not found'}), 404

    try:
        patient_name = f"{current_user.first_name or ''} {current_user.last_name or ''}".strip() or current_user.username
        metrics_data = [
            ['Metric', 'Value'],
            ['Age', str(prediction.age)],
            ['Gender', prediction.gender or 'N/A'],
            ['Systolic BP', f"{prediction.systolic_bp} mmHg"],
            ['Diastolic BP', f"{prediction.diastolic_bp} mmHg"],
            ['Cholesterol', f"{prediction.cholesterol} mg/dL"],
            ['BMI', f"{prediction.bmi}"],
            ['Glucose', f"{prediction.glucose} mg/dL"],
            ['Heart Rate', f"{prediction.heart_rate} bpm"],
        ]
        history_data = [
            ['Condition', 'Status'],
            ['Stroke', 'Yes' if prediction.stroke else 'No'],
            ['Hypertension', 'Yes' if prediction.hypertension else 'No'],
            ['Diabetes', 'Yes' if prediction.diabetes else 'No'],
            ['Current Smoker', 'Yes' if prediction.current_smoker else 'No'],
        ]
        recs = (prediction.recommendations or '').split('\n')
        pdf_buffer = _build_pdf_report(
            patient_name,
            prediction.risk_category,
            prediction.risk_percentage,
            metrics_data,
            history_data,
            recs,
        )
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'CVD_Report_{prediction_id}_{datetime.now().strftime("%Y%m%d")}.pdf'
        )
    except Exception as e:
        return jsonify({'message': f'Error generating PDF: {str(e)}'}), 500


@export_bp.route('/pdf/instant', methods=['POST'])
def export_instant_pdf():
    """Export an instant prediction PDF without requiring login."""
    data = request.get_json() or {}
    features = data.get('normalized_features') or {}
    recs = data.get('recommendations') or []

    try:
        metrics_data = [
            ['Metric', 'Value'],
            ['Age', str(int(features.get('age', 0)))],
            ['Gender', 'Male' if features.get('male') == 1 else 'Female'],
            ['Systolic BP', f"{features.get('sysBP', 0)} mmHg"],
            ['Diastolic BP', f"{features.get('diaBP', 0)} mmHg"],
            ['Cholesterol', f"{features.get('totChol', 0)} mg/dL"],
            ['BMI', f"{features.get('BMI', 0)}"],
            ['Glucose', f"{features.get('glucose', 0)} mg/dL"],
            ['Heart Rate', f"{features.get('heartRate', 0)} bpm"],
        ]
        history_data = [
            ['Condition', 'Status'],
            ['Stroke History', 'Yes' if features.get('prevalentStroke') else 'No'],
            ['Hypertension', 'Yes' if features.get('prevalentHyp') else 'No'],
            ['Diabetes', 'Yes' if features.get('diabetes') else 'No'],
            ['Current Smoker', 'Yes' if features.get('currentSmoker') else 'No'],
        ]
        pdf_buffer = _build_pdf_report(
            data.get('patient_name', 'Guest Patient'),
            data.get('risk_category', 'low'),
            data.get('risk_percentage', 0),
            metrics_data,
            history_data,
            recs,
            heart_age=data.get('heart_age'),
            derived_vitals=data.get('derived_vitals'),
            risk_drivers=data.get('risk_drivers'),
            suggested_labs=data.get('suggested_labs'),
        )
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f'CVD_Assessment_{datetime.now().strftime("%Y%m%d_%H%M")}.pdf'
        )
    except Exception as e:
        return jsonify({'message': f'Error generating PDF: {str(e)}'}), 500


@export_bp.route('/csv', methods=['GET'])
@export_bp.route('/csv/history', methods=['GET'])
@token_required
def export_history_csv(current_user):
    """Export prediction history as CSV"""
    try:
        predictions = HealthPrediction.query.filter_by(user_id=current_user.id)\
            .order_by(HealthPrediction.created_at.asc()).all()

        if not predictions:
            return jsonify({'message': 'No predictions to export'}), 404

        csv_buffer = io.StringIO()
        fieldnames = [
            'Date', 'Age', 'Gender', 'Systolic BP', 'Diastolic BP',
            'Cholesterol', 'BMI', 'Glucose', 'Heart Rate',
            'Stroke', 'Hypertension', 'Diabetes', 'Current Smoker',
            'Risk Score', 'Risk Percentage', 'Risk Category'
        ]

        writer = csv.DictWriter(csv_buffer, fieldnames=fieldnames)
        writer.writeheader()

        for pred in predictions:
            writer.writerow({
                'Date': pred.created_at.strftime('%Y-%m-%d %H:%M'),
                'Age': pred.age,
                'Gender': pred.gender or '',
                'Systolic BP': pred.systolic_bp,
                'Diastolic BP': pred.diastolic_bp,
                'Cholesterol': pred.cholesterol,
                'BMI': pred.bmi,
                'Glucose': pred.glucose,
                'Heart Rate': pred.heart_rate,
                'Stroke': pred.stroke,
                'Hypertension': pred.hypertension,
                'Diabetes': pred.diabetes,
                'Current Smoker': pred.current_smoker,
                'Risk Score': pred.risk_score,
                'Risk Percentage': pred.risk_percentage,
                'Risk Category': pred.risk_category
            })

        csv_buffer.seek(0)
        byte_buffer = io.BytesIO(csv_buffer.getvalue().encode())

        return send_file(
            byte_buffer,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f'CVD_History_{current_user.id}_{datetime.now().strftime("%Y%m%d")}.csv'
        )

    except Exception as e:
        return jsonify({'message': f'Error generating CSV: {str(e)}'}), 500
