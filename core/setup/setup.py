import os
import sys

# Create Django project
os.system('django-admin startproject heart_predictor')
os.chdir('heart_predictor')

# Create app
os.system('python manage.py startapp core')

# Create neural_net.py
with open('core/neural_net.py', 'w') as f:
    f.write('''import math
import random

class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes, learning_rate=0.1):
        self.input_nodes = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes
        self.learning_rate = learning_rate
        self.weights_ih = [[random.uniform(-1, 1) for _ in range(hidden_nodes)] for _ in range(input_nodes)]
        self.weights_ho = [[random.uniform(-1, 1) for _ in range(output_nodes)] for _ in range(hidden_nodes)]
        self.bias_h = [random.uniform(-1, 1) for _ in range(hidden_nodes)]
        self.bias_o = [random.uniform(-1, 1) for _ in range(output_nodes)]

    def sigmoid(self, x):
        if x < -709: return 0
        return 1 / (1 + math.exp(-x))

    def sigmoid_derivative(self, x):
        return x * (1 - x)

    def matrix_multiply(self, matrix, vector):
        output = []
        for i in range(len(matrix)):
            total = 0
            for j in range(len(matrix[i])):
                total += matrix[i][j] * vector[j]
            output.append(total)
        return output

    def vector_add(self, vector, bias):
        return [v + b for v, b in zip(vector, bias)]

    def predict(self, inputs):
        hidden_inputs = self.matrix_multiply(self.weights_ih, inputs)
        hidden_inputs = self.vector_add(hidden_inputs, self.bias_h)
        hidden_outputs = [self.sigmoid(x) for x in hidden_inputs]
        final_inputs = self.matrix_multiply(self.weights_ho, hidden_outputs)
        final_inputs = self.vector_add(final_inputs, self.bias_o)
        final_outputs = [self.sigmoid(x) for x in final_inputs]
        return final_outputs[0]

    def train(self, inputs, target):
        hidden_inputs = self.matrix_multiply(self.weights_ih, inputs)
        hidden_inputs = self.vector_add(hidden_inputs, self.bias_h)
        hidden_outputs = [self.sigmoid(x) for x in hidden_inputs]
        final_inputs = self.matrix_multiply(self.weights_ho, hidden_outputs)
        final_inputs = self.vector_add(final_inputs, self.bias_o)
        final_outputs = [self.sigmoid(x) for x in final_inputs]
        output_errors = [target - output for output in final_outputs]
        hidden_errors = []
        for i in range(self.hidden_nodes):
            total_error = 0
            for j in range(self.output_nodes):
                total_error += output_errors[j] * self.weights_ho[i][j]
            hidden_errors.append(total_error)
        for i in range(self.hidden_nodes):
            for j in range(self.output_nodes):
                gradient = output_errors[j] * self.sigmoid_derivative(final_outputs[j])
                self.weights_ho[i][j] += gradient * hidden_outputs[i] * self.learning_rate
        for j in range(self.output_nodes):
            gradient = output_errors[j] * self.sigmoid_derivative(final_outputs[j])
            self.bias_o[j] += gradient * self.learning_rate
        for i in range(self.input_nodes):
            for j in range(self.hidden_nodes):
                gradient = hidden_errors[j] * self.sigmoid_derivative(hidden_outputs[j])
                self.weights_ih[i][j] += gradient * inputs[i] * self.learning_rate
        for j in range(self.hidden_nodes):
            gradient = hidden_errors[j] * self.sigmoid_derivative(hidden_outputs[j])
            self.bias_h[j] += gradient * self.learning_rate

model = NeuralNetwork(input_nodes=13, hidden_nodes=8, output_nodes=1, learning_rate=0.05)
''')

# Create views.py
with open('core/views.py', 'w') as f:
    f.write('''import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.shortcuts import render
from .neural_net import model

def index(request):
    return render(request, 'index.html')

@csrf_exempt
@require_http_methods(["POST"])
def predict_heart_disease(request):
    try:
        data = json.loads(request.body)
        required_fields = 13
        inputs = data.get('features')
        if not inputs or len(inputs) != required_fields:
            return JsonResponse({'error': f'Invalid input. Expected {required_fields} features.'}, status=400)
        probability = model.predict(inputs)
        risk_level = "Low"
        if probability > 0.4: risk_level = "Medium"
        if probability > 0.7: risk_level = "High"
        return JsonResponse({'probability': float(probability), 'risk_level': risk_level, 'message': 'Prediction successful'})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)
''')

# Create urls.py
with open('core/urls.py', 'w') as f:
    f.write('''from django.urls import path
from . import views
urlpatterns = [
    path('', views.index, name='index'),
    path('api/predict/', views.predict_heart_disease, name='predict'),
]
''')

# Create templates folder and index.html
os.makedirs('core/templates', exist_ok=True)
with open('core/templates/index.html', 'w') as f:
    f.write('''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Heart Disease Predictor</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f0f2f5; padding: 20px; }
        .container { max-width: 500px; margin: 0 auto; background: white; padding: 25px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        h1 { text-align: center; color: #d63031; }
        input { width: 100%; padding: 10px; margin: 5px 0 15px; border: 1px solid #ddd; border-radius: 5px; box-sizing: border-box; }
        button { width: 100%; padding: 12px; background: #d63031; color: white; border: none; border-radius: 5px; cursor: pointer; font-size: 16px; }
        button:hover { background: #c0392b; }
        #result { margin-top: 20px; padding: 15px; border-radius: 5px; text-align: center; display: none; }
        .low { background: #d4edda; color: #155724; }
        .medium { background: #fff3cd; color: #856404; }
        .high { background: #f8d7da; color: #721c24; }
    </style>
</head>
<body>
<div class="container">
    <h1>❤️ Heart Disease Predictor</h1>
    <form id="predictForm">
        <label>Age</label><input type="number" id="age" required>
        <label>Sex (1=M, 0=F)</label><input type="number" id="sex" min="0" max="1" required>
        <label>Chest Pain (0-3)</label><input type="number" id="cp" min="0" max="3" required>
        <label>Blood Pressure</label><input type="number" id="trestbps" required>
        <label>Cholesterol</label><input type="number" id="chol" required>
        <label>Fasting Sugar >120 (1/0)</label><input type="number" id="fbs" min="0" max="1" required>
        <label>ECG (0-2)</label><input type="number" id="restecg" min="0" max="2" required>
        <label>Max Heart Rate</label><input type="number" id="thalach" required>
        <label>Exercise Angina (1/0)</label><input type="number" id="exang" min="0" max="1" required>
        <label>ST Depression</label><input type="number" step="0.1" id="oldpeak" required>
        <label>Slope (0-2)</label><input type="number" id="slope" min="0" max="2" required>
        <label>Vessels (0-3)</label><input type="number" id="ca" min="0" max="3" required>
        <label>Thal (3,6,7)</label><input type="number" id="thal" min="3" max="7" required>
        <button type="submit">Predict</button>
    </form>
    <div id="result"></div>
</div>
<script>
document.getElementById('predictForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    const features = [
        parseFloat(document.getElementById('age').value),
        parseFloat(document.getElementById('sex').value),
        parseFloat(document.getElementById('cp').value),
        parseFloat(document.getElementById('trestbps').value),
        parseFloat(document.getElementById('chol').value),
        parseFloat(document.getElementById('fbs').value),
        parseFloat(document.getElementById('restecg').value),
        parseFloat(document.getElementById('thalach').value),
        parseFloat(document.getElementById('exang').value),
        parseFloat(document.getElementById('oldpeak').value),
        parseFloat(document.getElementById('slope').value),
        parseFloat(document.getElementById('ca').value),
        parseFloat(document.getElementById('thal').value)
    ];
    const res = await fetch('/api/predict/', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({features: features})
    });
    const data = await res.json();
    const resultDiv = document.getElementById('result');
    resultDiv.style.display = 'block';
    resultDiv.className = data.risk_level.toLowerCase();
    resultDiv.innerHTML = '<h3>' + data.risk_level + ' Risk</h3><p>' + (data.probability*100).toFixed(2) + '%</p>';
});
</script>
</body>
</html>
''')

print("Setup complete! Now run:")
print("cd heart_predictor")
print("python manage.py runserver")
print("Then open http://127.0.0.1:8000/")