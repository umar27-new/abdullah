# core/neural_net.py
import math
import random

class NeuralNetwork:
    def __init__(self, input_nodes, hidden_nodes, output_nodes, learning_rate=0.1):
        self.input_nodes = input_nodes
        self.hidden_nodes = hidden_nodes
        self.output_nodes = output_nodes
        self.learning_rate = learning_rate

        # Initialize weights and biases with random values between -1 and 1
        # We use lists of lists instead of NumPy arrays
        self.weights_ih = [[random.uniform(-1, 1) for _ in range(hidden_nodes)] for _ in range(input_nodes)]
        self.weights_ho = [[random.uniform(-1, 1) for _ in range(output_nodes)] for _ in range(hidden_nodes)]
        self.bias_h = [random.uniform(-1, 1) for _ in range(hidden_nodes)]
        self.bias_o = [random.uniform(-1, 1) for _ in range(output_nodes)]

    # Activation Function: Sigmoid
    def sigmoid(self, x):
        # Prevent overflow
        if x < -709:
            return 0
        return 1 / (1 + math.exp(-x))

    # Derivative of Sigmoid (for backpropagation)
    def sigmoid_derivative(self, x):
        return x * (1 - x)

    # Matrix multiplication helper
    def matrix_multiply(self, matrix, vector):
        # matrix (list of lists) * vector (list)
        output = []
        for i in range(len(matrix)):
            total = 0
            for j in range(len(matrix[i])):
                total += matrix[i][j] * vector[j]
            output.append(total)
        return output

    # Vector addition helper
    def vector_add(self, vector, bias):
        return [v + b for v, b in zip(vector, bias)]

    # Forward Pass
    def predict(self, inputs):
        # Inputs to Hidden
        hidden_inputs = self.matrix_multiply(self.weights_ih, inputs)
        hidden_inputs = self.vector_add(hidden_inputs, self.bias_h)
        
        # Hidden Activations
        hidden_outputs = [self.sigmoid(x) for x in hidden_inputs]

        # Hidden to Output
        final_inputs = self.matrix_multiply(self.weights_ho, hidden_outputs)
        final_inputs = self.vector_add(final_inputs, self.bias_o)

        # Output Activations
        final_outputs = [self.sigmoid(x) for x in final_inputs]
        
        return final_outputs[0]

    # Training Function (Backpropagation)
    def train(self, inputs, target):
        # 1. Generate Prediction
        # Inputs to Hidden
        hidden_inputs = self.matrix_multiply(self.weights_ih, inputs)
        hidden_inputs = self.vector_add(hidden_inputs, self.bias_h)
        hidden_outputs = [self.sigmoid(x) for x in hidden_inputs]

        # Hidden to Output
        final_inputs = self.matrix_multiply(self.weights_ho, hidden_outputs)
        final_inputs = self.vector_add(final_inputs, self.bias_o)
        final_outputs = [self.sigmoid(x) for x in final_inputs]

        # 2. Calculate Errors (Target - Output)
        output_errors = [target - output for output in final_outputs]
        
        # Calculate Hidden Errors
        # We need to transpose weights_ho to match dimensions
        hidden_errors = []
        for i in range(self.hidden_nodes):
            total_error = 0
            for j in range(self.output_nodes):
                total_error += output_errors[j] * self.weights_ho[i][j]
            hidden_errors.append(total_error)

        # 3. Backpropagation / Update Weights
        
        # Update Hidden->Output Weights
        # delta = error * sigmoid_derivative * learning_rate
        for i in range(self.hidden_nodes):
            for j in range(self.output_nodes):
                gradient = output_errors[j] * self.sigmoid_derivative(final_outputs[j])
                self.weights_ho[i][j] += gradient * hidden_outputs[i] * self.learning_rate
            
        # Update Biases Output
        for j in range(self.output_nodes):
            gradient = output_errors[j] * self.sigmoid_derivative(final_outputs[j])
            self.bias_o[j] += gradient * self.learning_rate

        # Update Input->Hidden Weights
        for i in range(self.input_nodes):
            for j in range(self.hidden_nodes):
                gradient = hidden_errors[j] * self.sigmoid_derivative(hidden_outputs[j])
                self.weights_ih[i][j] += gradient * inputs[i] * self.learning_rate

        # Update Biases Hidden
        for j in range(self.hidden_nodes):
            gradient = hidden_errors[j] * self.sigmoid_derivative(hidden_outputs[j])
            self.bias_h[j] += gradient * self.learning_rate

# Initialize the global model
# We use 13 inputs (UCI Heart Disease dataset format) and 1 output
model = NeuralNetwork(input_nodes=13, hidden_nodes=8, output_nodes=1, learning_rate=0.05)