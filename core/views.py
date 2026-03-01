# core/views.py
import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from .neural_net import model
from django.shortcuts import render

@csrf_exempt
@require_http_methods(["POST"])
def predict_heart_disease(request):
    try:
        data = json.loads(request.body)
        
        # Expected format: [age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]
        # These correspond to the 13 features of the UCI Heart Disease dataset
        required_fields = 13
        inputs = data.get('features')

        if not inputs or len(inputs) != required_fields:
            return JsonResponse({'error': f'Invalid input. Expected {required_fields} features.'}, status=400)

        # Make prediction
        # The model returns a probability between 0 and 1
        probability = model.predict(inputs)
        
        # Determine risk level
        risk_level = "Low"
        if probability > 0.4:
            risk_level = "Medium"
        if probability > 0.7:
            risk_level = "High"

        return JsonResponse({
            'probability': float(probability),
            'risk_level': risk_level,
            'message': 'Prediction successful'
        })

    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


def index(request):
    return render(request, 'index.html')